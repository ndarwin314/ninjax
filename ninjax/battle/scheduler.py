"""Queue simultaneous actions and pause or resume replacement decisions."""
from functools import partial

import jax.lax
import jax.numpy as jnp
from jax import lax, random

from ninjax.ability_effects import refresh_trace_player, resume_ability
from ninjax.ability_rules import mycelium_might_applies
from ninjax.battle.actions import step_action, step_switch
from ninjax.battle.field import step_field
from ninjax.battle.ordering import action_order
from ninjax.battle.terastallization import tera_eligible, terastallize
from ninjax.battle.types import ActionType, Phase, Transformation
from ninjax.enums.moves import MoveFlags, MoveResult, MoveType
from ninjax.enums.abilities import AbilityEnum
from ninjax.knowledge import remember_ability
from ninjax.moves.properties import effective_priority
from ninjax.moves.execution import continuation_move, continuation_slot
from ninjax.moves.catalogue import MoveSlots
from ninjax.records.events import Cause, EventKind, capture_conditions_from_values, condition_values, emit
from ninjax.records.hits import HitOutcome
from ninjax.records.pending import commit_pending, empty_pending
from ninjax.enums.pokemon import Status
from ninjax.side.form_effects import reactive_form_update
from ninjax.side.item_effects import custap_priorities, refresh_paradox
from ninjax.side.illusion import record_public_moves
from ninjax.side.property_effects import _unpack_bank
from ninjax.side.state import InstructRequest


def _queued_move_order(p, i, ident, *, battle):
    """Read the selected move's integer priority, fractional modifier and category."""
    move = continuation_move(battle, p, ident, i)
    slows = mycelium_might_applies(battle.ability[p, 0], move.move_type[0])
    return effective_priority(battle, p, move)[0], jnp.where(slows, -1, 0), move.move_type[0]


def _continuation_id(volatile):
    """Get the move bound to a charge or repeat, excluding recharge."""
    c = volatile.continuation
    return jnp.where(c.locked.move_id != 0, c.locked.move_id, c.charging_move_id)


def _open_transition_phase(current):
    """Give a scalar phase a local prefix on modern decision states."""
    history = current.event_history
    if current.transition_events is None:
        return current.battle_with_writer()
    return current.battle.replace(events=empty_pending(history.data.shape[0]))


def _commit_transition_phase(current, battle, *, include_switches=False):
    """Return phase core and keep the accepted event destination outside it."""
    if current.transition_events is None:
        return current.store_battle(battle)
    history = commit_pending(current.event_history, battle.events, include_switches=include_switches)
    return current.replace(battle=battle.core(), transition_events=history)


def _queue_actions(current, actions):
    """Order the players' queued choices and preserve their actor slots."""
    key, order_key = random.split(current.key)
    v = current.battle.volatile_status
    continuation_id = _continuation_id(v)
    continuing = (actions.move_type == ActionType.CONTINUED) & (continuation_id[:, 0] != 0)
    move_ids = current.battle.active_move_field('identifier')[..., 0]
    players = jnp.arange(2)
    charge_indices = jax.vmap(partial(continuation_slot, current.battle))(players, continuation_id[:, 0])
    indices = jnp.where(continuing, charge_indices, jnp.clip(actions.index, 0, 3))

    release_ids = jnp.where(continuing, continuation_id[:, 0], 0)
    attack = (actions.move_type == ActionType.ATTACK) & (actions.index < 4)
    has_move = attack | continuing
    priorities, fractional, move_types = jax.vmap(partial(_queued_move_order, battle=current.battle))(
        players, indices, release_ids)
    struggle = (actions.move_type == ActionType.ATTACK) & (actions.index == 4)
    recharge = (actions.move_type == ActionType.CONTINUED) & v.continuation.recharging[:, 0]
    ordinary_action = has_move | struggle | recharge
    move_types = jnp.where(struggle | recharge, MoveType.PHYSICAL, move_types)
    fractional = jnp.where(struggle | recharge, 0, fractional)
    battle, fractional = custap_priorities(_open_transition_phase(current), move_types, fractional, ordinary_action)
    priorities = jnp.where(actions.move_type == ActionType.SWITCH, 7, jnp.where(has_move, priorities, 0))
    first, second = action_order(order_key, battle, priorities,
                                 fractional_priority=jnp.where(ordinary_action, fractional, 0))
    chosen_ids = move_ids[jnp.arange(2), indices]
    prepared = jnp.where(attack & ((chosen_ids == 264) | (chosen_ids == 690)), chosen_ids, 0)
    counter = jnp.select((attack & (chosen_ids == 68), attack & (chosen_ids == 243)),
                         (MoveType.PHYSICAL, MoveType.SPECIAL), default=-1).astype(jnp.int32)
    v = battle.volatile_status
    battle = battle.replace(volatile_status=v.replace(
        queued_move=v.queued_move.replace(
            queued_priority=priorities[:, None],
            queued_priority_valid=has_move[:, None],
            preparation=prepared[:, None], focus_lost=jnp.zeros((2, 1), bool))),
        damage_history=current.battle.damage_history.replace(counter_prepared=counter))
    for actor in (first, second):
        battle = emit(battle, EventKind.CONDITION, actor, detail=prepared[actor],
                      after=1, enabled=prepared[actor] != 0)
    return _commit_transition_phase(current, battle).replace(key=key, pending_actions=actions, queued_actor_slot=current.battle.active_index[:, 0],
                           order=jnp.stack((first, second)), cursor=jnp.int32(0), field_pending=jnp.bool_(True),
                           acting_player_mask=jnp.zeros(2, bool))


def _dispatch_queued_action(k, b, *, chosen, player):
    """Execute the bound action for its original surviving actor."""
    # The environment validated the switch when both players committed.
    # A queued Tera has already resolved as its own action before the move.
    applied = (chosen.transformation == Transformation.TERA) & b.active_field('is_terastallized', player)[0]
    chosen = chosen.replace(transformation=jnp.where(applied, Transformation.NONE, chosen.transformation))
    return step_action(k, b, chosen, player, switch_committed=True)


def _keep_key_state(k, b):
    """Preserve battle state and PRNG key when the actor does not execute."""
    return (k, b)


def _refresh_action_abilities(before, after):
    """Resume a suppressed ability after the opposing Gas source leaves or faints."""
    for player in (0, 1):
        same = before.active_index[player, 0] == after.active_index[player, 0]
        suppressed = before.ability[player, 0] == 0
        same_identity = before.ability_identity[player, 0] == after.ability_identity[player, 0]
        after = resume_ability(after, player, jnp.where(same & suppressed & same_identity, 0, -1))
        after = refresh_trace_player(player, after)
    return _weather_form_update(before, after)


def _weather_form_update(before, after):
    """Refresh weather-sensitive forms after an actual weather change."""
    changed = before.weather.weather != after.weather.weather
    return lax.cond(changed, _refresh_snow_forms, _keep_battle, after)


def _refresh_snow_forms(state):
    """Restore active Ice Face holders when a new snow field starts."""
    return reactive_form_update(reactive_form_update(state, 0, True), 1, True)


def _keep_battle(state):
    """Preserve forms when the weather itself is unchanged."""
    return state


def _tera_player(index, battle, *, order, declarations):
    """Resolve one declared transformation if its bound actor is present."""
    player = order[index]
    return lax.cond(declarations[player], terastallize, _skip_tera_player, battle, player)


def _skip_tera_player(battle, player):
    """Keep an actor that did not declare a transformation."""
    return battle


def _resolve_teras(current, *, declarations):
    """Resolve both players' transformation actions in Speed order."""
    key, order_key = random.split(current.key)
    order = jnp.stack(action_order(order_key, current.battle, jnp.zeros(2, jnp.int32)))
    battle = lax.fori_loop(0, 2, partial(_tera_player, order=order, declarations=declarations),
                           _open_transition_phase(current))
    return _commit_transition_phase(current, battle).replace(key=key)


def _action_snapshot(current):
    """Retain the pre-action core and scalar event cursor for move revelation."""
    return current.core(), current.event_history.count


def _prepare_queued_action(current, *, enabled=True, local_writer=False):
    """Prepare the actor and, for a scalar action, return a separate destination."""
    request = current.battle.instruct_request
    instructed = request.player >= 0
    dancing = instructed & request.dancer
    queued = current.order[jnp.minimum(current.cursor, 1)]
    player = jnp.where(instructed, request.player, queued)
    chosen = current.pending_actions[player]
    chosen = chosen.replace(index=jnp.where(instructed, request.move_index, chosen.index),
                            move_type=jnp.where(instructed, ActionType.ATTACK, chosen.move_type),
                            transformation=jnp.where(instructed, Transformation.NONE, chosen.transformation))
    # Switch actions precede transformations, which precede all move actions.
    declarations = ((current.pending_actions.transformation == Transformation.TERA) &
                    tera_eligible(current.battle) &
                    (current.queued_actor_slot == current.battle.active_index[:, 0]))
    current = lax.cond(enabled & (chosen.move_type != ActionType.SWITCH) & jnp.any(declarations),
        partial(_resolve_teras, declarations=declarations), _keep_episode, current)
    other = 1-player
    other_action = current.pending_actions.move_type[other]
    volatile = current.battle.volatile_status
    other_pending = jnp.where(instructed, (current.cursor < 2) & (queued == other), current.cursor == 0)
    later = (other_pending & (current.battle.active_field('current_hp', other)[0] > 0) &
             (current.queued_actor_slot[other] == current.battle.active_index[other, 0]))
    will_act = later & ((other_action == ActionType.ATTACK) | (other_action == ActionType.SWITCH) |
                        (other_action == ActionType.CONTINUED))
    continuation_id = _continuation_id(volatile)[:, 0]
    pending = later & ((other_action == ActionType.ATTACK) | ((other_action == ActionType.CONTINUED) &
        (continuation_id[other] != 0)))
    own_action = current.pending_actions.move_type[player]
    own_pending = (instructed & (current.cursor < 2) & (queued == player) &
                   ((own_action == ActionType.ATTACK) |
                    ((own_action == ActionType.CONTINUED) & (continuation_id[player] != 0))))
    other_index = current.pending_actions.index[other]
    charged_index = continuation_slot(current.battle, other, continuation_id[other])
    other_index = jnp.where(other_action == ActionType.CONTINUED, charged_index, jnp.clip(other_index, 0, 3))
    released = jnp.where(other_action == ActionType.CONTINUED, continuation_id[other], 0)
    category = continuation_move(current.battle, other, released, other_index).move_type[0]
    category = jnp.where((other_action == ActionType.ATTACK) & (current.pending_actions.index[other] == 4), MoveType.PHYSICAL, category)
    battle_with_context = current.battle.replace(instruct_request=InstructRequest(), volatile_status=volatile.replace(
        queued_move=volatile.queued_move.replace(
            last_action=volatile.queued_move.last_action.at[player, 0].set(~will_act),
            external_execution=volatile.queued_move.external_execution.at[:, 0].set(False).at[player, 0].set(instructed),
            dancer_execution=volatile.queued_move.dancer_execution.at[:, 0].set(False).at[player, 0].set(dancing),
            pending_move=volatile.queued_move.pending_move.at[:, 0].set(False).at[other, 0].set(pending).at[player, 0].set(own_pending),
            pending_move_type=volatile.queued_move.pending_move_type.at[other, 0].set(category),
            pending_actor_slot=volatile.queued_move.pending_actor_slot.at[other, 0].set(current.queued_actor_slot[other]))))
    bound_slot = jnp.where(instructed, request.slot, current.queued_actor_slot[player])
    can_act = (current.battle.active_field('current_hp', player)[0] > 0) & (bound_slot == current.battle.active_index[player, 0])
    # Gravity can cancel a previously committed airborne release.
    can_act &= ((chosen.move_type != ActionType.CONTINUED) | (continuation_id[player] != 0) |
                volatile.continuation.recharging[player, 0])
    # Install the copied payload into an action-local slot. The original slot
    # is restored after dispatch, including when the copied move is interrupted.
    compact = isinstance(battle_with_context.team.moves, MoveSlots)
    original = battle_with_context.active_move_slots(player, chosen.index)
    copied = (battle_with_context.last_executed_move if compact
              else _unpack_bank(battle_with_context.last_executed_move, original))
    moves = jax.tree.map(partial(_dance_move_slot, player=player, slot=bound_slot,
                                 index=chosen.index, enabled=dancing),
                         battle_with_context.team.moves, copied)
    v = battle_with_context.volatile_status
    called = v.called_move
    called = called.replace(
        called_move_id=called.called_move_id.at[player, 0].set(jnp.where(
            dancing, copied.identifier[0], called.called_move_id[player, 0])),
        temporary_slot=called.temporary_slot.at[player, 0].set(jnp.where(
            dancing, chosen.index, called.temporary_slot[player, 0])),
        caller_id=called.caller_id.at[player, 0].set(jnp.where(
            dancing, original.identifier[0], called.caller_id[player, 0])),
        caller_pp=called.caller_pp.at[player, 0].set(jnp.where(
            dancing, original.current_pp[0], called.caller_pp[player, 0])),
        caller_max_pp=called.caller_max_pp.at[player, 0].set(jnp.where(
            dancing, original.max_pp[0], called.caller_max_pp[player, 0])),
        caller_implemented=called.caller_implemented.at[player, 0].set(jnp.where(
            dancing, original.implemented[0], called.caller_implemented[player, 0])))
    battle_with_context = battle_with_context.replace(team=battle_with_context.team.replace(moves=moves),
                                                       volatile_status=v.replace(called_move=called))
    battle_with_context = remember_ability(battle_with_context, player, AbilityEnum.DANCER, dancing & can_act)
    if local_writer:
        history = current.event_history
        writer = empty_pending(history.data.shape[0], track_moves=True)
    else:
        writer = current.event_history
    battle_with_context = battle_with_context.replace(events=writer)
    battle_with_context = emit(battle_with_context, EventKind.ABILITY, player,
                               detail=AbilityEnum.DANCER, enabled=enabled & dancing & can_act)
    operands = (_action_snapshot(current), battle_with_context, chosen, player, can_act,
                original, dancing, bound_slot, continuation_id, instructed)
    return (current.event_history, operands) if local_writer else operands


def _execute_queued_action(current):
    """Dispatch the prepared actor and commit its aftermath with a single history."""
    separate = current.transition_events is not None
    if separate:
        history, operands = _prepare_queued_action(current, local_writer=True)
    else:
        history = None
        operands = _prepare_queued_action(current)
    before, battle_with_context, chosen, player, can_act, *tail = operands
    key, battle = lax.cond(can_act,
        partial(_dispatch_queued_action, chosen=chosen, player=player),
        _keep_key_state, before[0].key, battle_with_context)
    return _complete_queued_action(before, key, battle, chosen, player, can_act, *tail,
                                   separate_history=separate, history=history)


def _complete_queued_action(before, key, battle, chosen, player, can_act, original,
                            dancing, bound_slot, continuation_id, instructed, *,
                            separate_history=True, history=None):
    """Compare core states and reveal only moves announced after the saved cursor."""
    current, event_start = before
    called = battle.volatile_status.called_move
    original = original.replace(current_pp=jnp.where(
        dancing, called.caller_pp[player, 0], original.current_pp))
    moves = jax.tree.map(partial(_dance_move_slot, player=player, slot=bound_slot,
                                 index=chosen.index, enabled=dancing), battle.team.moves, original)
    called = called.replace(
        called_move_id=called.called_move_id.at[player, 0].set(jnp.where(
            dancing, 0, called.called_move_id[player, 0])),
        temporary_slot=called.temporary_slot.at[player, 0].set(jnp.where(
            dancing, -1, called.temporary_slot[player, 0])))
    battle = battle.replace(team=battle.team.replace(moves=moves),
                            volatile_status=battle.volatile_status.replace(called_move=called))
    v = battle.volatile_status
    completed = can_act & ((chosen.move_type == ActionType.ATTACK) | (continuation_id[player] != 0))
    succeeded = completed & (v.move_history.move_result[player, 0] == MoveResult.SUCCEEDED) & (
        battle.hit_results[0].outcome != HitOutcome.PROTECTED)
    move_id = jnp.where(v.called_move.called_move_id[player, 0] != 0,
                        v.called_move.called_move_id[player, 0], v.move_history.last_move_id[player, 0])
    executed = (battle.last_executed_move if isinstance(battle.last_executed_move, MoveSlots)
                else _unpack_bank(battle.last_executed_move, original))
    move_id = jnp.where(dancing, executed.identifier[0], move_id)
    dancer = 1 - player
    dance = (succeeded & ~dancing & ((executed.move_flags[0] & MoveFlags.DANCE) != 0) &
             (battle.ability[dancer, 0] == AbilityEnum.DANCER) &
             (battle.active_field('current_hp', dancer)[0] > 0) &
             (battle.volatile_status.continuation.semi_invulnerability[dancer, 0] == 0) &
             (battle.instruct_request.player < 0) & (battle.winner < 0))
    followup = battle.instruct_request
    followup = followup.replace(player=jnp.where(dance, dancer, followup.player),
        slot=jnp.where(dance, battle.active_index[dancer, 0], followup.slot),
        move_index=jnp.where(dance, 0, followup.move_index),
        dancer=jnp.where(dance, True, followup.dancer))
    battle = battle.replace(volatile_status=v.replace(queued_move=v.queued_move.replace(
        preparation=v.queued_move.preparation.at[player, 0].set(0),
        external_execution=v.queued_move.external_execution.at[player, 0].set(False),
        dancer_execution=v.queued_move.dancer_execution.at[player, 0].set(False),
        focus_lost=v.queued_move.focus_lost.at[player, 0].set(False))),
        instruct_request=followup,
        damage_history=battle.damage_history.replace(last_successful_move_this_turn=jnp.where(
            succeeded, move_id, battle.damage_history.last_successful_move_this_turn)))

    battle = _refresh_action_abilities(current.battle, battle)
    battle = refresh_paradox(battle)
    battle = capture_conditions_from_values(condition_values(current.battle), battle)
    # The scalar action uses a local prefix. Rebase it before checking
    # announcements, so rows beyond the real destination remain invisible.
    if history is not None:
        battle = battle.replace(events=commit_pending(history, battle.events, include_switches=True))
    slot = current.battle.active_index[player, 0]
    spent = battle.team.moves.current_pp[player, slot, :, 0] < current.battle.team.moves.current_pp[player, slot, :, 0]
    called_id = battle.volatile_status.called_move.called_move_id[player, 0]
    ids = battle.team.moves.identifier[player, slot, :, 0]
    called = (called_id != 0) & (ids == called_id)
    # An announced move stays public even when Leppa immediately restores its PP.
    events = battle.events
    announced = (~dancing & (ids > 0) & (battle.used_move_ids[player, slot] == ids) &
                 events.announced_moves(event_start, player, slot, ids))
    revealed = spent | called | announced
    known = current.revealed_moves.at[player, slot].set(current.revealed_moves[player, slot] | revealed)
    disguised = (battle.illusion_slot[player] >= 0) & (battle.active_index[player, 0] == slot)
    copied = battle.volatile_status.properties.copied_slots[player]
    battle = record_public_moves(battle, player, slot, ids, revealed & ~copied, disguised)
    has_bench = jnp.any(current.selected & (battle.team.current_hp[..., 0] > 0) &
                       (jnp.arange(6) != battle.active_index), axis=1)
    pivot = (battle.winner < 0) & battle.switch_requested & (battle.active_field('current_hp')[:, 0] > 0) & has_bench
    revival = (battle.winner < 0) & battle.revival_requested
    battle = battle.replace(switch_requested=jnp.zeros(2, bool), revival_requested=jnp.zeros(2, bool),
                            switch_transfer=jnp.where(pivot, battle.switch_transfer, 0))
    requested = pivot | revival
    updated = current.replace(key=key, battle=battle, revealed_moves=known, cursor=current.cursor + ~instructed,
        phase=jnp.where(jnp.any(revival), Phase.REVIVAL, jnp.where(jnp.any(pivot), Phase.REPLACEMENT, Phase.TURN)),
        acting_player_mask=requested)
    return updated.separate_history() if separate_history else updated


def _dance_move_slot(bank, move, *, player, slot, index, enabled):
    """Replace one move leaf only while an external dance is executing."""
    existing = bank[player, slot, index]
    return bank.at[player, slot, index].set(jnp.where(enabled, move, existing))


def _keep_episode(c):
    """Preserve the episode when a conditional scheduler branch is skipped."""
    return c


def _resolve_queued_action(_, current):
    """Resolve queued action."""
    execute = _execute_queued_action
    work = (current.cursor < 2) | (current.battle.instruct_request.player >= 0)
    return lax.cond(work & (current.battle.winner < 0) & ~jnp.any(current.acting_player_mask), execute,
                    _keep_episode, current)


def _finish_turn(current):
    """Apply field effects once after the queued actions finish."""
    before = _open_transition_phase(current).replace(
        event_context=current.battle.event_context.replace(
            source=jnp.int32(-1),
            move_id=jnp.int32(0),
            cause=jnp.int32(Cause.FIELD)))
    key, battle = step_field(current.key, before)
    battle = capture_conditions_from_values(condition_values(before), battle)
    return _commit_transition_phase(current, battle, include_switches=True).replace(
        key=key, turn=current.turn + 1, field_pending=jnp.bool_(False))


def _execute_replacement(key, battle, player, index):
    """Switch the requested active slot during a replacement phase."""
    return step_switch(key, battle, player, index, False)


def _skip_replacement(key, battle, player, index):
    """Preserve state and key for a player not awaiting replacement."""
    return key, battle


def _revive_party_member(key, battle, player, index):
    """Restore a selected fainted member without changing the active position."""
    history = battle.events
    battle = battle.core()
    team = battle.team
    hp = jnp.maximum(1, team.max_hp[player, index] // 2)
    team = team.replace(
        current_hp=team.current_hp.at[player, index, 0].set(hp),
        is_alive=team.is_alive.at[player, index, 0].set(True),
        status=team.status.at[player, index, 0].set(Status.NONE),
        sleep_counter=team.sleep_counter.at[player, index, 0].set(0))
    return key, battle.replace(team=team, events=history)


def replace_player(player, carry):
    """Preserve player order, switch keys and condition snapshots."""
    current, actions = carry
    active = current.acting_player_mask[player] & (current.battle.winner < 0)
    branch = jnp.where(active, jnp.where(current.phase == Phase.REVIVAL, 2, 1), 0)
    key, battle = lax.switch(branch, (_skip_replacement, _execute_replacement, _revive_party_member),
                             current.key, current.battle_with_writer(), player, actions.index[player])

    # A replacement requested after residuals joins before the next turn.
    # Showdown advances activeTurns before that turn's move choices.
    v = battle.volatile_status
    entry = jnp.where((branch == 1) & ~current.field_pending,
                      battle.turn_number - 1, v.entry_turn[player, 0])
    battle = battle.replace(volatile_status=v.replace(entry_turn=v.entry_turn.at[player, 0].set(entry)))
    battle = refresh_paradox(battle)
    battle = capture_conditions_from_values(condition_values(current.battle), battle)
    return current.store_battle(battle).replace(key=key), actions


def replace_active(current, actions):
    """Apply sequential replacements with the accumulated writer outside the loop."""
    history = current.event_history
    # The destination itself bounds the retained prefix. Saturation only
    # affects overflow after the local writer has captured that prefix.
    battle = current.battle.replace(events=empty_pending(history.data.shape[0]))
    current, _ = lax.fori_loop(0, 2, replace_player, (current.store_battle(battle), actions))
    events = commit_pending(history, current.event_history, include_switches=True)
    return current.store_battle(current.battle.replace(events=events)).replace(
        acting_player_mask=jnp.zeros(2, bool))


def advance_turn(state, actions):
    """Execute queued choices with a transition writer beside the battle core."""
    state = state.separate_history()
    select = _queue_actions


    was_turn = state.phase == Phase.TURN
    state = lax.cond(was_turn, select, replace_active, state, actions)
    # A completed turn awaiting fainted replacements must not run field effects again.
    finished_replacement = ~state.field_pending
    state = state.replace(phase=jnp.int32(Phase.TURN))

    resolve = _resolve_queued_action

    # Each ordinary action can enqueue an immediate Instruct or Dancer
    # execution, and an instructed dance can in turn trigger Dancer.
    state = lax.fori_loop(0, 6, resolve, state)
    finish = _finish_turn
    state = lax.cond((state.cursor == 2) & (state.battle.instruct_request.player < 0) &
                     (state.battle.winner < 0) & ~jnp.any(state.acting_player_mask) & ~finished_replacement,
                     finish, _keep_episode, state)
    needs = (state.battle.active_field('current_hp')[:, 0] <= 0) & jnp.any((state.battle.team.current_hp[..., 0] > 0) & state.selected, axis=1)
    waiting = jnp.any(state.acting_player_mask)
    needs = (state.battle.winner < 0) & jnp.where(waiting, state.acting_player_mask, needs)
    phase = jnp.where(waiting & (state.phase == Phase.REVIVAL), Phase.REVIVAL, Phase.REPLACEMENT)
    state = state.replace(phase=jnp.where(jnp.any(needs), phase, Phase.TURN),
                          acting_player_mask=jnp.where(jnp.any(needs), needs, jnp.ones(2, bool)))
    shown = jnp.where(state.battle.illusion_slot >= 0, state.battle.illusion_slot, state.battle.active_index[:, 0])
    revealed = state.revealed.at[jnp.arange(2), shown].set(True)
    revealed = revealed | state.battle.illusion_broken
    return state.replace(revealed=revealed)
