"""Status helpers for immutable JAX battle state."""
from functools import partial
from typing import Tuple

import chex
import jax
import jax.numpy as jnp
import jax.random as random

from ninjax.ability_effects import ability_move
from ninjax.battle.switching import force_switch_target, forced_switch_move, queue_entry_recovery
from ninjax.enums.abilities import AbilityEnum
from ninjax.enums.moves import MoveFlags
from ninjax.enums.field import TerrainEnum
from ninjax.enums.pokemon import StatEnum, Status
from ninjax.moves.model import Move
from ninjax.moves.heal_bell import heal_bell
from ninjax.moves.protection import apply_protection
from ninjax.records.events import Cause, EventKind, emit
from ninjax.records.hits import HitOutcome, HitRecipient, record_hit
from ninjax.records.pending import commit_pending, empty_pending
from ninjax.restrictions import apply_persistent_restriction, attempt_restriction
from ninjax.side.faint_effects import clear_destiny_bond, direct_faint
from ninjax.side.electric_charge import set_electric_charge
from ninjax.side.field_conditions import FIELD_CONDITION_MOVES, add_toxic_spikes, field_condition_effect, field_status, set_terrain, set_weather
from ninjax.side.hp_effects import pay_hp_cost, take_damage_percent, take_damage_value
from ninjax.side.infatuation import apply_infatuation
from ninjax.side.item_effects import after_hp_change, force_eat_berry, is_berry, recycle_item, status_berry, swap_items
from ninjax.side.property_effects import COPY_MOVES, STAT_MOVES, TYPE_MOVES, copy_move, stat_move, transform, type_move
from ninjax.side.queries import ability_against_move
from ninjax.side.residual_conditions import RESIDUAL_STATUS_MOVES, apply_residual_status
from ninjax.side.stat_effects import stat_changes
from ninjax.side.stat_healing import belly_drum, stockpile, strength_sap, swallow, weather_heal
from ninjax.side.state import BattleState, InstructRequest
from ninjax.side.status_effects import apply_confusion, confusion_blocked, set_status, status_blocked
from ninjax.side.updates import update_active_fields


def _direct_status_move_heal(c, *, player, mon):
    """Use the existing sleep counter's decrement-before-action convention."""

    c = update_active_fields(c, player, sleep_counter=jnp.array([3]))
    c = c.replace(toxic_counter=c.toxic_counter.at[player].set(0))
    c = emit(c, EventKind.STATUS, player, before=mon.status[0], after=Status.SLEEP)

    return status_berry(take_damage_value(c, player, -mon.max_hp, False), player)


def _direct_status_move_record_hit(s, *, player):
    """Direct status move record hit."""
    return record_hit(s, 0, player, HitOutcome.FAILED)


def _direct_status_move_rest(args, *, player):
    """Replace an existing major status with two full turns of Rest sleep."""
    key, s = args
    mon = s.active[player]
    eligible = (mon.current_hp[0] < mon.max_hp) & (mon.status[0] != Status.SLEEP) & (mon.current_hp[0] > 0)
    # Reuse terrain and ability sleep checks, but allow Rest to replace a
    # burn/poison/paralysis. Failed sleep attempts restore the original state.
    # The probe can emit a status clear and the new sleep status. It
    # suppresses item callbacks and uses a self-inflicted status cause.
    history = s.events
    candidate = s.replace(events=empty_pending(2))
    candidate = update_active_fields(candidate, player, status=jnp.zeros_like(mon.status))
    key, candidate = set_status(key, candidate, player, jnp.array([Status.SLEEP]), activate_items=False,
                                source=player, cause=Cause.STATUS)
    success = eligible & (candidate.active.status[player, 0] == Status.SLEEP)
    pending = candidate.events.replace(count=jnp.where(success, candidate.events.count, 0),
                                       overflow=success & candidate.events.overflow)
    core = jax.tree.map(partial(jnp.where, success), candidate.core(), s.core())
    state = core.replace(events=commit_pending(history, pending))
    heal = partial(_direct_status_move_heal, player=player, mon=mon)
    # Rest's failure needs an explicit move outcome for Stomping Tantrum.
    result = jax.lax.cond(success, heal, partial(_direct_status_move_record_hit, player=player), state)
    return key, result


def _direct_status_move_assign(p, s, *, average):
    """Assign HP directly: Pain Split is neither damage nor healing."""
    mon = s.active[p]
    hp = jnp.minimum(average, mon.max_hp).reshape((1,))
    s = emit(s, EventKind.HP, p, before=mon.current_hp, after=hp,
        hp_change=hp-mon.current_hp,
        hp_fraction_change=(jnp.ceil(hp/mon.max_hp*100)-jnp.ceil(mon.current_hp/mon.max_hp*100))/100,
        enabled=hp[0] != mon.current_hp[0])
    return update_active_fields(s, p, current_hp=hp)


def _direct_status_move_after_hp_change(p, s):
    """Direct status move after hp change."""
    return after_hp_change(s, p)


def _direct_status_move_split(args):
    """Set both HP values to their original mean before reactive healing."""
    key, s = args
    history = s.events
    # Each side contributes one split row, a Sitrus item row, and at most
    # two reactive healing rows. Keep both assignments before either berry.
    s = s.replace(events=empty_pending(8))
    average = jnp.maximum(1, jnp.sum(s.active.current_hp) // 2)
    assign = partial(_direct_status_move_assign, average=average)
    s = jax.lax.fori_loop(0, 2, assign, s)
    s = jax.lax.fori_loop(0, 2, _direct_status_move_after_hp_change, s)
    return key, s.replace(events=commit_pending(history, s.events))


def _pay_substitute_cost(s, *, player, cost):
    """Apply direct HP cost, then announce the new Substitute."""
    s = _install_substitute(s, player=player, cost=cost)
    return emit(s, EventKind.CONDITION, player, detail=13, before=0, after=1)


def _install_substitute(s, *, player, cost):
    """Resolve HP cost before announcing the new Substitute."""
    s = pay_hp_cost(s, player, jnp.array([cost]))
    v = s.volatile_status
    return s.replace(volatile_status=v.replace(substitute_hp=v.substitute_hp.at[player, 0].set(cost)))


def _substitute_terms(state, player):
    """Return the exact cost and eligibility before paying any HP."""
    mon = state.active[player]
    cost = mon.max_hp // 4
    v = state.volatile_status
    eligible = (v.substitute_hp[player, 0] == 0) & (mon.max_hp > 1) & (4 * mon.current_hp[0] > mon.max_hp)
    return cost, eligible


def create_substitute(state, player):
    """Spend a quarter of maximum HP to create a switch-cleared Substitute."""
    cost, eligible = _substitute_terms(state, player)
    history = state.events
    # The cost can emit HP and three Sitrus reaction rows. Creation follows.
    local = state.replace(events=empty_pending(5))
    local = jax.lax.cond(eligible, partial(_pay_substitute_cost, player=player, cost=cost), _identity, local)
    return local.replace(events=commit_pending(history, local.events))


def create_shed_tail_substitute(state, player):
    """Pay half maximum HP and create a quarter-HP Shed Tail Substitute."""
    max_hp = state.active.max_hp[player]
    cost = (max_hp + 1) // 2
    state = pay_hp_cost(state, player, jnp.array([cost]))
    v = state.volatile_status
    state = state.replace(volatile_status=v.replace(
        substitute_hp=v.substitute_hp.at[player, 0].set(max_hp // 4)))
    return emit(state, EventKind.CONDITION, player, detail=13, before=0, after=1)


def do_status_move(key: chex.PRNGKey, state: BattleState, attacker_idx, move: Move, stat_index, boost_value) -> Tuple[chex.PRNGKey, BattleState]:
    """Execute a status move and commit its drag through the shared continuation."""
    forced = forced_switch_move(move)
    key, state = jax.lax.cond(
        forced,
        _unchanged_key_state,
        partial(_status_move_effects, attacker_idx=attacker_idx, move=move,
                stat_index=stat_index, boost_value=boost_value),
        key, state)
    return force_switch_target(key, state, attacker_idx, wind=move.identifier[0] == 18,
                               enabled=forced, target_ability=ability_against_move(state, 1-attacker_idx, move)[0],
                               ignore_entry_ability=move.ignore_ability[0])


def _record_item_swap_blocked(s, *, attacker_idx):
    """Record a blocked Trick or Switcheroo attempt."""
    return record_hit(s, 0, 1-attacker_idx, HitOutcome.BLOCKED)


def _status_swap_items(k, s, *, attacker_idx):
    """Exchange both held items, marking an unsuccessful attempt."""

    s, success = swap_items(s, attacker_idx, 1-attacker_idx)
    s = jax.lax.cond(
        success,
        _identity,
        partial(_record_item_swap_blocked, attacker_idx=attacker_idx),
        s,
    )
    return k, s


def _apply_memento(s, *, attacker_idx, move):
    """Faint even when abilities or stage limits prevent the drops."""


    target = 1 - attacker_idx
    ability = ability_against_move(s, target, move)[0]
    s = stat_changes(s, target, jnp.array([1, 3]), jnp.array([-2, -2]), True,
                     source=attacker_idx, target_ability=ability)
    return direct_faint(s, attacker_idx, attacker_idx, Cause.SELF_KO)


def _status_memento(k, s, *, attacker_idx, move):
    """Lower both offensive stats and directly faint after reaching target."""
    result = s.hit_results[0]
    reached = (result.outcome == HitOutcome.HIT) & (result.recipient == HitRecipient.POKEMON)
    history = s.events
    # Each opposing drop can reveal Mirror Armor, write a stage and trigger
    # a response. The direct user faint contributes up to two rows.
    s = s.replace(events=empty_pending(8))
    s = jax.lax.cond(reached, partial(_apply_memento, attacker_idx=attacker_idx, move=move), _identity, s)
    return k, s.replace(events=commit_pending(history, s.events))


def _status_destiny_bond(k, s, *, attacker_idx):
    """Activate Destiny Bond without consuming another random key."""
    return (k, use_destiny_bond(s, attacker_idx))


def _status_substitute(k, s, *, attacker_idx):
    """Create Substitute without consuming another random key."""
    return (k, create_substitute(s, attacker_idx))


def _ability_status(key, state, *, player, ident):
    """Dispatch an ability override or suppression."""
    state, success = ability_move(state, player, ident)
    return key, state, success


def _stat_status(key, state, *, player, ident):
    """Dispatch a stage or raw stat replacement."""
    return key, stat_move(state, player, ident), jnp.bool_(True)


def _copy_status(key, state, *, player, ident):
    """Dispatch moveset copying and full Transform."""
    state, success = jax.lax.cond(ident == 144, _transform_move, copy_move, state, player, ident)
    return key, state, success


def _transform_move(state, player, ident):
    """Return the result of a full Transform."""
    return transform(state, player)


def _type_status(key, state, *, player, ident):
    """Dispatch a type change with its explicit PRNG key."""
    return type_move(key, state, player, ident)


def _status_property(key, state, *, attacker_idx, move):
    """Mutate active properties and mark unsuccessful attempts."""
    ident = move.identifier[0]
    branch = jnp.select((jnp.isin(ident, jnp.array(TYPE_MOVES)), jnp.isin(ident, jnp.array(STAT_MOVES)),
                         jnp.isin(ident, jnp.array(COPY_MOVES))), (1, 2, 3), default=0)
    target = jnp.where(move.target_self[0], attacker_idx, 1-attacker_idx)
    handlers = (_ability_status, _type_status, _stat_status, _copy_status)
    key, state, success = jax.lax.switch(branch,
        tuple(partial(handler, player=attacker_idx, ident=ident) for handler in handlers), key, state)
    return key, jax.lax.cond(success, _identity, partial(_record_status_failure, target=target), state)


def _status_direct(k, s, *, attacker_idx, move):
    """Resolve Rest or Pain Split through their direct status implementation."""

    return direct_status_move(k, s, attacker_idx, move)


def _status_persistent_restriction(key, state, *, attacker_idx, move):
    """Apply Torment or Imprison and mark a repeat or immune attempt as failed."""
    history = state.events
    # A target's Mental Herb can consume itself while clearing Torment.
    state = state.replace(events=empty_pending(1))
    state, success = apply_persistent_restriction(state, attacker_idx, move)
    target = jnp.where(move.target_self[0], attacker_idx, 1 - attacker_idx)
    state = jax.lax.cond(success, _identity, partial(_record_status_failure, target=target), state)
    return key, state.replace(events=commit_pending(history, state.events))


def _status_recovery_request(key, state, *, attacker_idx, move):
    """Request revival or sacrifice the user for a later entrant's recovery."""
    player = attacker_idx
    ident = move.identifier[0]
    slots = jnp.arange(6) != state.active_index[player, 0]
    hp = state.team.current_hp[player, :, 0]
    candidates = slots & state.roster[player]
    revive = ident == 863
    eligible = jnp.any(candidates & jnp.where(revive, hp == 0, hp > 0))
    state = state.replace(
        revival_requested=state.revival_requested.at[player].set(revive & eligible))
    state = queue_entry_recovery(state, player, lunar_dance=ident == 461, enabled=~revive & eligible)
    history = state.events
    # Healing Wish and Lunar Dance directly faint, emitting HP and faint rows.
    state = state.replace(events=empty_pending(2))
    state = jax.lax.cond(~revive & eligible, partial(direct_faint, player=player, source=player, cause=Cause.SELF_KO),
                         _identity, state)
    state = jax.lax.cond(revive & ~eligible, partial(_record_status_failure, target=player), _identity, state)
    return key, state.replace(events=commit_pending(history, state.events))


def _stuff_cheeks(state, *, player):
    """Gain Defense before force-feeding the user's berry."""
    history = state.events
    # One self-stage row and at most four berry consumption and effect rows.
    state = state.replace(events=empty_pending(5))
    berry = is_berry(state.active_field('item', player)[0])
    defense = StatEnum.DEFENSE
    before = state.boosts.normal_boosts[player, defense]
    state = stat_changes(state, player, jnp.array([defense]), jnp.array([jnp.where(berry, 2, 0)]))
    boosted = state.boosts.normal_boosts[player, defense] != before
    state = force_eat_berry(state, player, boosted)
    state = jax.lax.cond(~boosted, partial(_record_status_failure, target=player), _identity, state)
    return state.replace(events=commit_pending(history, state.events))


def _teatime_eater(player, state, *, eligible):
    """Feed one of the eligible active Pokémon."""
    return force_eat_berry(state, player, eligible[player])


def _teatime(state, *, player):
    """Gather eligible holders, then visit them in side order for Teatime."""
    hidden = state.volatile_status.continuation.semi_invulnerability[:, 0] != 0
    ability = state.ability[:, 0]
    own = jnp.arange(2) == player
    reached = ~hidden | own | (ability == AbilityEnum.NO_GUARD) | (ability[player] == AbilityEnum.NO_GUARD)
    eligible = (reached & (own | (ability != AbilityEnum.GOOD_AS_GOLD)) &
                (state.active_field('current_hp')[:, 0] > 0) & is_berry(state.active_field('item')[:, 0]))
    history = state.events
    # Each holder can emit consumption, status and confusion cures, and
    # Cheek Pouch healing. Visit both holders before committing their rows.
    state = state.replace(events=empty_pending(8))
    state = jax.lax.fori_loop(0, 2, partial(_teatime_eater, eligible=eligible), state)
    state = jax.lax.cond(jnp.any(eligible), _identity, partial(_record_status_failure, target=player), state)
    return state.replace(events=commit_pending(history, state.events))


def _recycle(state, *, player):
    """Restore recoverable item memory or record a failed attempt."""
    state, success = recycle_item(state, player)
    return jax.lax.cond(success, _identity, partial(_record_status_failure, target=player), state)


def _status_item_use(key, state, *, attacker_idx, move):
    """Dispatch forced berry use or held-item recovery."""
    ident = move.identifier[0]
    branch = jnp.select((ident == 747, ident == 752), (0, 1), default=2)
    return key, jax.lax.switch(branch,
        (partial(_stuff_cheeks, player=attacker_idx), partial(_teatime, player=attacker_idx),
         partial(_recycle, player=attacker_idx)), state)


def _parting_shot(key, state, *, attacker_idx, move):
    """Apply the drops and request a pivot for the resolved user."""
    target = 1 - attacker_idx
    ability = ability_against_move(state, target, move)[0]
    before = state.boosts.normal_boosts[target]
    state = stat_changes(state, target, move.boost_stat, move.boost_stages, True,
                         source=attacker_idx, target_ability=ability)
    changed = jnp.any(state.boosts.normal_boosts[target] != before)
    # Mirror Armor also allows the pivot when the reflected drops cannot land.
    success = changed | (ability == AbilityEnum.MIRROR_ARMOR)
    hit = jnp.where(success, HitOutcome.HIT, HitOutcome.FAILED)
    state = record_hit(state, 0, target, hit, jnp.where(success, HitRecipient.POKEMON, HitRecipient.NONE))
    return key, state.replace(switch_requested=state.switch_requested.at[attacker_idx].set(success))


def _status_residual(key, state, *, attacker_idx, move):
    """Apply the residual using the final source selected by hit routing."""
    target = jnp.where(move.target_self[0], attacker_idx, 1-attacker_idx)
    history = state.events
    # The final condition announcement follows either the self-stage vector
    # or Ghost Curse's HP cost and possible berry reactions.
    state = state.replace(events=empty_pending(max(move.boost_stat.size, 4) + 1))
    old = state.event_context
    state = state.replace(event_context=old.replace(source=jnp.asarray(attacker_idx, jnp.int32)))
    state, success = apply_residual_status(state, attacker_idx, move)
    state = state.replace(event_context=old)
    state = jax.lax.cond(success, _identity, partial(_record_status_failure, target=target), state)
    return key, state.replace(events=commit_pending(history, state.events))


def _special_status(key, state, *, attacker_idx, move):
    """Dispatch stat-cost and contextual healing moves through shared helpers."""
    ident = move.identifier[0]
    branch = jnp.select((ident == 187, ident == 254, ident == 256, ident == 668),
                        (0, 1, 2, 3), default=4)
    return key, jax.lax.switch(branch, (
        partial(belly_drum, player=attacker_idx),
        partial(stockpile, player=attacker_idx),
        partial(swallow, player=attacker_idx),
        partial(strength_sap, player=attacker_idx, move=move),
        partial(weather_heal, player=attacker_idx, ident=ident)), state)


def _tidy_up(state, player):
    """Remove both sides' hazards and substitutes, then raise Attack and Speed."""
    history = state.events
    # Two substitute removals and two self-stage changes are possible.
    state = state.replace(events=empty_pending(4))
    hazards = state.hazards
    had_hazards = jnp.any(jnp.stack([jnp.any(x != 0) for x in jax.tree.leaves(hazards)]))
    substitutes = state.volatile_status.substitute_hp
    had_substitute = jnp.any(substitutes > 0)
    state = state.replace(
        hazards=jax.tree.map(jnp.zeros_like, hazards),
        volatile_status=state.volatile_status.replace(substitute_hp=jnp.zeros_like(substitutes)))
    state = emit(state, EventKind.CONDITION, player, detail=13, before=1, after=0,
                 enabled=substitutes[player, 0] > 0)
    state = emit(state, EventKind.CONDITION, 1-player, detail=13, before=1, after=0,
                 enabled=substitutes[1-player, 0] > 0)
    before = state.boosts.normal_boosts[player]
    state = stat_changes(state, player, jnp.array([StatEnum.ATTACK, StatEnum.SPEED]), jnp.array([1, 1]))
    success = had_hazards | had_substitute | jnp.any(before != state.boosts.normal_boosts[player])
    state = jax.lax.cond(success, _identity, partial(_record_status_failure, target=player), state)
    return state.replace(events=commit_pending(history, state.events))


def _take_heart(state, player):
    """Boost Special Attack and Special Defense and cure the user's status."""
    history = state.events
    # Both self-stage changes precede the single status cure.
    state = state.replace(events=empty_pending(3))
    before = state.boosts.normal_boosts[player]
    status = state.active_field('status', player)[0]
    state = stat_changes(state, player, jnp.array([StatEnum.SPECIAL_ATTACK, StatEnum.SPECIAL_DEFENSE]),
                         jnp.array([1, 1]))
    state = update_active_fields(state, player, status=jnp.array([Status.NONE]), sleep_counter=jnp.array([0]))
    state = state.replace(toxic_counter=state.toxic_counter.at[player].set(0))
    success = (status != Status.NONE) | jnp.any(before != state.boosts.normal_boosts[player])
    state = jax.lax.cond(success, _identity, partial(_record_status_failure, target=player), state)
    return state.replace(events=commit_pending(history, state.events))


def _cost_boost(state, player, move):
    """Apply Fillet Away or Clangorous Soul's boosts before paying its HP cost."""
    hp = state.active_field('current_hp', player)[0]
    maximum = state.active_stats(player)[0]
    soul = move.identifier[0] == 775
    numerator = jnp.where(soul, 33, 50)
    eligible = (maximum > 1) & (100 * hp > numerator * maximum)
    before = state.boosts.normal_boosts[player]
    history = state.events
    # Each self-stage vector entry emits at most one row. The HP cost can
    # emit HP, a Sitrus item, and two healing rows. Reject both the rows and
    # overflow when eligibility or the boost check fails.
    candidate = state.replace(events=empty_pending(move.boost_stat.size + 4))
    candidate = stat_changes(candidate, player, move.boost_stat, move.boost_stages)
    changed = jnp.any(before != candidate.boosts.normal_boosts[player])
    success = eligible & changed
    cost = jnp.maximum(1, maximum * numerator // 100)
    candidate = pay_hp_cost(candidate, player, jnp.reshape(cost, (1,)))
    pending = candidate.events.replace(count=jnp.where(success, candidate.events.count, 0),
                                       overflow=success & candidate.events.overflow)
    core = jax.tree.map(partial(jnp.where, success), candidate.core(), state.core())
    state = core.replace(events=commit_pending(history, pending))
    return jax.lax.cond(success, _identity, partial(_record_status_failure, target=player), state)


def _status_cleanup_or_cost(key, state, *, attacker_idx, move):
    """Dispatch self-targeted cleanup, status curing, and HP-cost boosts."""
    branch = jnp.select((move.identifier[0] == 882, move.identifier[0] == 850,
                         move.identifier[0] == 215), (0, 1, 2), default=3)
    return key, jax.lax.switch(branch, (
        partial(_tidy_up, player=attacker_idx), partial(_take_heart, player=attacker_idx),
        partial(heal_bell, player=attacker_idx),
        partial(_cost_boost, player=attacker_idx, move=move)), state)


def _timed_condition_status(key, state, *, attacker_idx, move):
    """Start or toggle a field condition and record rejected reapplication."""
    history = state.events
    state, success = field_condition_effect(state.core(), attacker_idx, move)
    target = jnp.where(move.target_self[0], attacker_idx, 1 - attacker_idx)
    state = jax.lax.cond(success, _identity, partial(_record_status_failure, target=target), state)
    return key, state.replace(events=history)


def _instruct_status(key, state, *, attacker_idx):
    """Queue a repeat of the target's last eligible slot, using its own PP."""
    target = 1 - attacker_idx
    v = state.volatile_status
    moves = state.active_move_slots(target)
    previous = v.move_history.last_move_id[target, 0]
    matches = (moves.identifier[:, 0] == previous) & (previous > 0)
    index = jnp.argmax(matches).astype(jnp.int32)
    move = moves[index]
    flags = int(MoveFlags.FAIL_INSTRUCT | MoveFlags.CHARGE | MoveFlags.RECHARGE)
    eligible = jnp.any(matches) & move.implemented[0] & (move.current_pp[0] > 0)
    eligible &= ((move.move_flags[0] & flags) == 0) & (v.queued_move.preparation[target, 0] == 0)
    eligible &= (v.continuation.charging_move_id[target, 0] == 0) & ~v.continuation.recharging[target, 0]
    eligible &= v.continuation.locked.move_id[target, 0] == 0
    request = InstructRequest(
        player=jnp.where(eligible, target, -1).astype(jnp.int32),
        slot=jnp.where(eligible, state.active_index[target, 0], -1).astype(jnp.int32),
        move_index=jnp.where(eligible, index, -1).astype(jnp.int32))
    state = state.replace(instruct_request=request)
    state = emit(state, EventKind.CONDITION, target, detail=689, after=1, enabled=eligible)
    return key, jax.lax.cond(eligible, _identity, partial(_record_status_failure, target=target), state)


def _status_move_effects(key, state, attacker_idx, move, stat_index, boost_value):
    """Select a status handler, leaving forced switching to its dispatch path."""
    branch = status_handler_index(move)
    history = state.events
    # The generic handler can write HP (4), status and reactions (14),
    # confusion (5), attraction (2), field callbacks (17), restrictions (3),
    # Charge (1), and up to three rows per target-stage entry. All other
    # handlers fit within 48 rows, including both ability lifecycle changes.
    capacity = min(history.data.shape[0], max(48, 46 + 3 * move.boost_stat.size))
    state = state.replace(events=empty_pending(capacity))
    key, state = jax.lax.switch(
        branch,
        (
            partial(_status_direct, attacker_idx=attacker_idx, move=move),
            partial(_status_memento, attacker_idx=attacker_idx, move=move),
            partial(_status_swap_items, attacker_idx=attacker_idx),
            partial(_status_destiny_bond, attacker_idx=attacker_idx),
            partial(_status_substitute, attacker_idx=attacker_idx),
            partial(_status_property, attacker_idx=attacker_idx, move=move),
            partial(_status_persistent_restriction, attacker_idx=attacker_idx, move=move),
            partial(_status_recovery_request, attacker_idx=attacker_idx, move=move),
            partial(_status_item_use, attacker_idx=attacker_idx, move=move),
            partial(_parting_shot, attacker_idx=attacker_idx, move=move),
            partial(_status_residual, attacker_idx=attacker_idx, move=move),
            partial(_special_status, attacker_idx=attacker_idx, move=move),
            partial(_timed_condition_status, attacker_idx=attacker_idx, move=move),
            partial(_instruct_status, attacker_idx=attacker_idx),
            partial(_status_cleanup_or_cost, attacker_idx=attacker_idx, move=move),
            partial(_generic_status_move, attacker_idx=attacker_idx, move=move,
                    stat_index=stat_index, boost_value=boost_value),
        ),
        key,
        state,
    )
    return key, state.replace(events=commit_pending(history, state.events))


def status_handler_index(move):
    """Return the status handler selected by the move identifier."""
    ident = move.identifier[0]
    # Special moves bypass generic status metadata. Unmatched identifiers
    # explicitly select the generic handler, rather than relying on clamping.
    return jnp.select(
        ((ident == 156) | (ident == 220),  # Rest / Pain Split
         ident == 262,                     # Memento
         (ident == 271) | (ident == 415),   # Trick / Switcheroo
         ident == 194,                     # Destiny Bond
         ident == 164,                     # Substitute
         jnp.isin(ident, jnp.array((272, 285, 380, 388, 493, 494) + TYPE_MOVES + STAT_MOVES + COPY_MOVES)),
         (ident == 259) | (ident == 286),  # Torment / Imprison
         (ident == 361) | (ident == 461) | (ident == 863),
         (ident == 747) | (ident == 752) | (ident == 278),
         ident == 575, jnp.isin(ident, jnp.array(RESIDUAL_STATUS_MOVES)),
         jnp.isin(ident, jnp.array([187, 254, 256, 668, 235, 236, 234, 659])),
         jnp.isin(ident, jnp.array(FIELD_CONDITION_MOVES)), ident == 689,
         jnp.isin(ident, jnp.array([215, 775, 850, 868, 882]))),
        (0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14),
        default=15,
    )


def _activate_destiny_bond(s, *, player):
    """Keep the bond until the user's next action attempt or departure."""
    v = s.volatile_status
    s = s.replace(volatile_status=v.replace(destiny_bond=v.destiny_bond.at[player, 0].set(True)))
    return emit(s, EventKind.CONDITION, player, detail=16, before=0, after=1)


def _fail_destiny_bond(s, *, player):
    """Clear and mark a consecutive Destiny Bond attempt as blocked."""

    return record_hit(clear_destiny_bond(s, player), 0, player, HitOutcome.BLOCKED)


def use_destiny_bond(state, player):
    """Activate Destiny Bond, or remove it and fail on consecutive execution."""
    active = state.volatile_status.destiny_bond[player, 0]
    history = state.events
    # Either branch can emit at most one condition row.
    state = state.replace(events=empty_pending(1))
    state = jax.lax.cond(
        active,
        partial(_fail_destiny_bond, player=player),
        partial(_activate_destiny_bond, player=player),
        state,
    )
    return state.replace(events=commit_pending(history, state.events))


def _apply_move_status(k, s, *, source, target, move, ability):
    """Apply the move status effect to its selected target."""
    return set_status(k, s, target, move.status_effect,
                      target_ability=ability, source=source, cause=Cause.MOVE, move_id=move.identifier[0])


def _record_status_failure(s, *, target):
    """Record an unsuccessful status move independently of HP changes."""
    return record_hit(s, 0, target, HitOutcome.FAILED)


def _apply_primary_confusion(key, state, target, ability):
    """Apply a primary confusion attempt through the shared immunity/berry path."""
    return apply_confusion(key, state, target, target_ability=ability)


def _skip_primary_confusion(key, state, target, ability):
    """Preserve key/state when this status move has no confusion component."""
    return key, state


def _generic_status_move(key, state, attacker_idx, move, stat_index, boost_value):
    """Apply the generic status-move fields and return the key and state.

    The selected target can receive healing, status, stat stages, and hazards;
    weather, terrain, and Perish Song update field-wide state. Effect coverage
    is partial, and field durations are currently fixed at five turns.
    """
    key, protect_key = random.split(key)
    state, guard_failed = apply_protection(state, attacker_idx, move, random.uniform(protect_key))
    target = jnp.where(move.target_self[0], attacker_idx, 1 - attacker_idx)
    ability = jnp.where(move.target_self[0], state.ability[attacker_idx],
                        ability_against_move(state, target, move))
    # Record these explicit failure conditions independently of HP deltas, so
    # previous-turn move results distinguish failed healing/status attempts.
    heal_failed = (move.healing_fraction[0] > 0) & (state.active.current_hp[target, 0] >= state.active.max_hp[target])
    status_failed = ((move.status_effect[0] != Status.NONE) &
                     status_blocked(state, target, move.status_effect,
                                    target_ability=ability, source=attacker_idx, cause=Cause.MOVE)[0])
    roost_succeeds = (move.identifier[0] == 355) & (state.active.current_hp[attacker_idx, 0] > 0) & (state.active.current_hp[attacker_idx, 0] < state.active.max_hp[attacker_idx])
    state = take_damage_percent(state, target, -move.healing_fraction)
    v = state.volatile_status
    state = state.replace(volatile_status=v.replace(roost=v.roost.at[attacker_idx, 0].set(
        v.roost[attacker_idx, 0] | (roost_succeeds & ~state.active.is_terastallized[attacker_idx, 0]))))
    key, state = jax.lax.cond(
        move.status_effect[0] != Status.NONE,
        partial(_apply_move_status, source=attacker_idx, target=target, move=move, ability=ability),
        _unchanged_key_state,
        key,
        state,
    )

    old_normal = state.boosts.normal_boosts[target]
    old_accuracy = state.boosts.acc_boosts[target]
    state = stat_changes(state, target, move.boost_stat, move.boost_stages, target != attacker_idx,
                        source=attacker_idx, target_ability=ability[0])
    # Pure stat moves fail if every represented stage change was prevented.
    stat_failed = jnp.any(move.boost_stages != 0) & jnp.all(old_normal == state.boosts.normal_boosts[target]) & jnp.all(old_accuracy == state.boosts.acc_boosts[target])
    # A successful confusion attempt counts even if Lum Berry immediately cures
    # it. Conversely Swagger/Flatter can succeed solely through their boosts.
    confusion_eligible = ~confusion_blocked(state, target, ability[0])
    key, state = jax.lax.cond(move.primary_confusion[0],
        _apply_primary_confusion, _skip_primary_confusion, key, state, target, ability[0])
    stat_success = jnp.any(move.boost_stages != 0) & ~stat_failed
    confusion_failed = move.primary_confusion[0] & ~confusion_eligible & ~stat_success
    attract = move.identifier[0] == 213
    state, attracted = apply_infatuation(state, target, attacker_idx, target_ability=ability[0], enabled=attract)
    attract_failed = attract & ~attracted
    stat_failed &= ~move.primary_confusion[0]
    # Reapplying an active field condition fails without refreshing its timer.
    field_failed = ((move.weather_effect[0] != 0) & (state.weather.weather == move.weather_effect[0])) | (
        (move.terrain_effect[0] != 0) & (state.terrain.terrain == move.terrain_effect[0])) | (
        (move.identifier[0] == 115) & (state.side_conditions.reflect[attacker_idx, 0] > 0))
    # Chilly Reception can pivot even when snow was already active.
    field_failed &= move.identifier[0] != 881
    state = field_status(state, attacker_idx, move)
    # Defense Curl's stage boost and its Rollout power effect have separate
    # lifetimes. The power effect persists even if the Defense stage is capped.
    v = state.volatile_status
    curled = v.defense_curl[attacker_idx, 0] | (move.identifier[0] == 111)
    state = state.replace(volatile_status=v.replace(
        defense_curl=v.defense_curl.at[attacker_idx, 0].set(curled)))

    state, restriction_failed = attempt_restriction(state, attacker_idx, move)
    state = set_weather(state, move.weather_effect[0], 5)
    state = set_terrain(state, move.terrain_effect[0], 5)
    # Perish Song checks TryHit on each Pokémon. These abilities protect only the opponent.
    foe_ability = ability_against_move(state, 1-attacker_idx, move)[0]
    foe_protected = (foe_ability == AbilityEnum.SOUNDPROOF) | (foe_ability == AbilityEnum.GOOD_AS_GOLD)
    can_hear = (jnp.arange(2)[:, None] == attacker_idx) | ~foe_protected
    state = state.replace(perish_turns=jnp.where(
        move.perish_effect[0] & (state.perish_turns < 0) & can_hear, 4, state.perish_turns))
    # Hazard IDs encode none, Stealth Rock, Sticky Web, Spikes, and Toxic
    # Spikes. Layered hazards are capped at their represented maximum.
    hazard = move.hazard_effect[0]
    state = state.replace(
        hazards=state.hazards.replace(
            stealth_rocks=state.hazards.stealth_rocks.at[target].set(state.hazards.stealth_rocks[target] | (hazard == 1)),
            sticky_webs=state.hazards.sticky_webs.at[target].set(state.hazards.sticky_webs[target] | (hazard == 2)),
            spikes=state.hazards.spikes.at[target].set(jnp.minimum(3, state.hazards.spikes[target] + (hazard == 3)))))
    state = add_toxic_spikes(state, target, hazard == 4)
    state = set_electric_charge(state, attacker_idx, enabled=move.identifier[0] == 268)
    # Charge's volatile succeeds even when its Special Defense is capped.
    stat_failed &= move.identifier[0] != 268
    failed = guard_failed | heal_failed | status_failed | stat_failed | confusion_failed | attract_failed | field_failed | restriction_failed
    state = jax.lax.cond(failed, partial(_record_status_failure, target=target), _identity, state)
    return key, state


def direct_status_move(key, state, player, move):
    """Resolve Rest and Pain Split without running ordinary damage callbacks."""
    rest = partial(_direct_status_move_rest, player=player)
    split = _direct_status_move_split
    return jax.lax.cond(move.identifier[0] == 156, rest, split, (key, state))


def _identity(x):
    """Preserve the operand when a conditional effect is skipped."""
    return x


def _unchanged_key_state(k, s):
    """Skip an effect without advancing the key or changing state."""
    return (k, s)
