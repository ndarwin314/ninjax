"""Finalization helpers for immutable JAX battle state."""
from functools import partial

import jax
import jax.numpy as jnp

from ninjax.enums.abilities import AbilityEnum
from ninjax.enums.items import ItemEnum as I
from ninjax.enums.moves import MoveFlags, MoveHpCost
from ninjax.enums.pokemon import StatEnum as S, StatEnum, Status
from ninjax.knowledge import remember_ability
from ninjax.moves.model import Move
from ninjax.moves.theft import magician_after_move, pickpocket_after_move
from ninjax.pokemon import Pokemon
from ninjax.records.events import Cause, EventKind, emit
from ninjax.records.hits import HitOutcome, HitRecipient
from ninjax.records.pending import commit_pending, empty_pending
from ninjax.side.faint_effects import direct_faint
from ninjax.side.hp_effects import pay_hp_cost, take_damage_value
from ninjax.side.item_effects import after_hp_change, consume, update_items
from ninjax.side.stat_effects import stat_changes
from ninjax.side.stat_healing import consume_stockpile
from ninjax.side.state import BattleState
from ninjax.side.updates import add_boosts, update_active_fields


def _apply_self_stat_changes(s, *, attacker_idx, move):
    """Apply the self-stage vector gated by the once-per-move roll."""
    return stat_changes(s, attacker_idx, move.self_stat, move.self_stages)


def _apply_self_ko(s, *, attacker_idx):
    """Remove the remaining user HP for a self-KO move."""
    return direct_faint(s, attacker_idx, attacker_idx, Cause.SELF_KO)


def _apply_recoil_damage(state, *, player, damage, direct=False):
    """Commit recoil with the user's attribution and restore the action context."""
    source, cause = state.event_context.source, state.event_context.cause
    state = state.replace(
        event_context=state.event_context.replace(
            source=jnp.asarray(player, jnp.int32),
            cause=jnp.int32(Cause.RECOIL)))
    if direct:
        state = pay_hp_cost(state, player, damage, source=player)
    else:
        state = take_damage_value(state, player, damage, False, source=player)
    return state.replace(
        event_context=state.event_context.replace(
            source=source,
            cause=cause))


def _apply_move_recoil(state, player, move, hp_lost):
    """Apply damage recoil or a fixed HP cost once after all damaging hits."""
    ability = state.ability[player, 0]
    cost = move.hp_cost[0] != MoveHpCost.NONE
    # Showdown treats Chloroblast as ordinary recoil and Steel Beam as a
    # named damage condition. Rock Head only prevents the former.
    rock_head_bypassed = move.hp_cost[0] == MoveHpCost.ON_DAMAGE_OR_FAILURE
    enabled = ((move.recoil[0] | cost) & (hp_lost > 0) &
               ((ability != AbilityEnum.ROCK_HEAD) | rock_head_bypassed) &
               (ability != AbilityEnum.MAGIC_GUARD) &
               (state.active_field('current_hp', player)[0] > 0))
    # Ordinary recoil uses total damage across all recipients. Fixed costs use
    # max HP and round half up independently of how much damage the move dealt.
    damage_recoil = jnp.floor(hp_lost * move.recoil_percent[0] + .5).astype(jnp.int32)
    amount = jnp.maximum(1, jnp.where(cost, (state.active_stats(player)[0] + 1) // 2, damage_recoil))
    return jax.lax.cond(enabled, partial(_apply_recoil_damage, player=player, damage=amount),
                        _identity, state)


def _finish_damaging_move(state: BattleState, attacker_idx, move: Move, hp_lost, defender: Pokemon, self_effect=True) -> BattleState:
    """Run once-per-move effects before the action faint checkpoint.

    ``hp_lost`` is the total HP removed from Pokémon and Substitutes.
    ``defender`` is the snapshot from before the first hit. ``self_effect`` is
    the caller's once-per-move chance outcome, shared by all self stat changes.
    """

    state = _apply_move_recoil(state, attacker_idx, move, hp_lost)

    # Recharge moves require a successful hit, including a hit
    # on Substitute or a knockout. Misses and blocked attempts never reach here.
    v = state.volatile_status
    alive = state.active_field('current_hp', attacker_idx)[0] > 0
    recharge = ((move.move_flags[0] & MoveFlags.RECHARGE) != 0) & alive
    glaive = (move.identifier[0] == 862) & alive & (state.hit_results[0].outcome == HitOutcome.HIT)
    state = state.replace(volatile_status=v.replace(
        continuation=v.continuation.replace(recharging=v.continuation.recharging.at[attacker_idx, 0].set(
            v.continuation.recharging[attacker_idx, 0] | recharge)),
        glaive_rush=v.glaive_rush.at[attacker_idx, 0].set(v.glaive_rush[attacker_idx, 0] | glaive)))
    state = emit(state, EventKind.CONDITION, attacker_idx, detail=15, before=0, after=1, enabled=recharge)
    state = emit(state, EventKind.CONDITION, attacker_idx, detail=862, before=0, after=1, enabled=glaive)
    suppressed = (move.move_flags[0] & MoveFlags.SHEER_FORCE_BOOST) != 0
    state = jax.lax.cond(
        (state.active.current_hp[attacker_idx, 0] > 0) & self_effect & ~suppressed,
        partial(_apply_self_stat_changes, attacker_idx=attacker_idx, move=move),
        _identity,
        state,
    )
    state = after_move_finished(state, 1-attacker_idx, attacker_idx, move, buffered=False)
    after_secondary = ~(suppressed & (state.ability[attacker_idx, 0] == AbilityEnum.SHEER_FORCE))
    state = pickpocket_after_move(state, attacker_idx, move, enabled=after_secondary)
    # The attacker's after-secondary callbacks are collected before Magician
    # receives an item, so a newly stolen Life Orb cannot recoil this move.
    callback_item = state.effective_item(attacker_idx)[0]
    state = magician_after_move(state, attacker_idx, move, enabled=after_secondary)
    state = after_move(state, attacker_idx, move, hp_lost > 0, callback_item=callback_item)
    state = jax.lax.cond(move.identifier[0] == 664, _finish_sparkling_aria, _keep_target, state, attacker_idx)
    state = jax.lax.cond(
        move.self_ko[0],
        partial(_apply_self_ko, attacker_idx=attacker_idx),
        _identity,
        state,
    )
    return state


def finish_damaging_move(state: BattleState, attacker_idx, move: Move, hp_lost, defender: Pokemon, self_effect=True) -> BattleState:
    """Resolve the complete damaging-move aftermath with ordered local rows."""
    finish = partial(_finish_damaging_move, attacker_idx=attacker_idx, move=move,
                     hp_lost=hp_lost, defender=defender, self_effect=self_effect)
    # Per callback: recoil 4, two conditions, target reaction 9, each
    # ability theft up to 13 including White Herb, post-move effects 4,
    # Sparkling Aria 1, self-KO 2, plus one row per self-stage slot.
    return _finish_with_pending(state, finish, capacity=48 + move.self_stat.size)


def _finish_with_pending(state, finish, *, capacity):
    """Run an ordered finalization block and append its bounded event prefix."""
    history = state.events
    # If history is smaller, later rows only make its overflow flag sticky.
    local = min(capacity, history.data.shape[0])
    result = finish(state.replace(events=empty_pending(local)))
    return result.replace(events=commit_pending(history, result.events))


def _finish_sparkling_aria(state, player):
    """Consume the landed secondary and cure the target if the user survived."""
    target = 1 - player
    volatile = state.volatile_status
    status = state.active_field('status', target)
    cure = (volatile.sparkling_aria[target, 0] & (status == Status.BURN) &
            (state.active_field('current_hp', player)[0] > 0) &
            (state.active_field('current_hp', target)[0] > 0))
    state = state.replace(volatile_status=volatile.replace(
        sparkling_aria=volatile.sparkling_aria.at[target, 0].set(False)))
    return update_active_fields(state, target, status=jnp.where(cure, Status.NONE, status))


def _finish_attempt(state, player, move):
    """Resolve effects that depend on the recorded outcome of a move attempt."""
    outcome = state.hit_results[0].outcome
    failed = (outcome == HitOutcome.MISS) | (outcome == HitOutcome.BLOCKED) | (outcome == HitOutcome.IMMUNE) | (outcome == HitOutcome.PROTECTED)
    # Interrupted or rejected selections never reach this hook with a failed
    # hit result. Steel Beam rounds up here; crash damage retains its floor.
    fixed_cost = move.hp_cost[0] == MoveHpCost.ON_DAMAGE_OR_FAILURE
    cost = (move.implemented[0] & (move.crashes[0] | fixed_cost) & failed &
            (state.ability[player, 0] != AbilityEnum.MAGIC_GUARD) &
            (state.active_field('current_hp', player)[0] > 0))
    amount = jnp.maximum(1, (state.active_stats(player)[0] + fixed_cost.astype(jnp.int32)) // 2)
    # Spit Up consumes the stockpile even on a miss or blocked hit. Actions
    # interrupted before execution never enter this finalization path.
    spent = (move.identifier[0] == 255) & (state.volatile_status.stockpile_count[player, 0] > 0)
    state = jax.lax.cond(spent, partial(consume_stockpile, player=player), _identity, state)

    return update_items(
        jax.lax.cond(
            cost,
            partial(_apply_recoil_damage, player=player, damage=amount),
            _identity,
            state,
        ),
    )


def finish_attempt(state, player, move):
    """Resolve a failed attempt and commit its ordered cleanup events."""
    # Stockpile reversal emits two rows, recoil at most four, and each
    # holder's item update at most nine, including White Herb restoration.
    return _finish_with_pending(state, partial(_finish_attempt, player=player, move=move), capacity=24)


def _struggle_recoil(state, *, player):
    """Apply quarter-max-HP Struggle recoil and record any resulting faint."""
    max_hp = state.active_stats(player)[0]
    damage = jnp.maximum(1, (max_hp + 2) // 4)
    return _apply_recoil_damage(state, player=player, damage=damage, direct=True)


def _apply_throat_spray(s, *, player):
    """Apply throat spray."""
    return add_boosts(s, player, S.SPECIAL_ATTACK, 1)


def after_move(state, player, move, dealt_damage, *, callback_item=None):
    """Apply Life Orb recoil before the surviving user's Throat Spray effect."""
    mon = state.active[player]
    item = state.effective_item(player)[0] if callback_item is None else callback_item
    orb = ((mon.current_hp[0] > 0) & dealt_damage & (item == I.LIFE_ORB) &
           (state.ability[player, 0] != AbilityEnum.MAGIC_GUARD) &
           ~(((move.move_flags[0] & MoveFlags.SHEER_FORCE_BOOST) != 0) &
             (state.ability[player, 0] == AbilityEnum.SHEER_FORCE)))
    damage = jnp.maximum(1, mon.max_hp // 10)
    state = jax.lax.cond(orb, partial(_apply_recoil_damage, player=player, damage=damage),
                         _identity, state)
    alive = state.active_field('current_hp', player)[0] > 0
    spray = alive & move.sound[0] & (item == I.THROAT_SPRAY)
    state = consume(state, player, spray)
    return jax.lax.cond(spray, partial(_apply_throat_spray, player=player), _identity, state)


def after_move_finished(state: BattleState, defender_idx, attacker_idx, move, damage=None, *, buffered=True):
    """Resolve target threshold abilities before their deferred berry update."""
    apply = partial(_finish_target, defender_idx=defender_idx, attacker_idx=attacker_idx,
                    move=move, damage=damage)
    # Delayed damage also calls this checkpoint outside ordinary finalization.
    return _finish_with_pending(state, apply, capacity=9) if buffered else apply(state)


def _finish_target(state, *, defender_idx, attacker_idx, move, damage):
    """Write the ability reveal and stages before the target's item check."""
    hits = state.hit_results[:]
    actual = (hits.outcome == HitOutcome.HIT) & (hits.recipient == HitRecipient.POKEMON)
    if damage is None:
        damage = jnp.sum(jnp.where(actual, hits.damage, 0), dtype=jnp.int32)
    else:
        actual = actual[:1]
    hp = state.active_field('current_hp', defender_idx)[0]
    maximum = state.active_stats(defender_idx)[0]
    ability = state.ability[defender_idx, 0]
    suppress = (((move.move_flags[0] & MoveFlags.SHEER_FORCE_BOOST) != 0) &
                (state.ability[attacker_idx, 0] == AbilityEnum.SHEER_FORCE))
    crossed = ((hp > 0) & (damage > 0) & (2 * hp <= maximum) &
               (2 * (hp + damage) > maximum) & ~suppress)
    berserk = crossed & (ability == AbilityEnum.BERSERK)
    shell = crossed & (ability == AbilityEnum.ANGER_SHELL)
    previous = state.event_context
    state = state.replace(event_context=previous.replace(
        source=jnp.asarray(defender_idx, jnp.int32), cause=jnp.int32(Cause.OTHER), move_id=jnp.int32(0)))
    state = remember_ability(state, defender_idx, ability, berserk | shell)
    state = emit(state, EventKind.ABILITY, defender_idx, detail=ability, enabled=berserk | shell)
    indices = jnp.array([StatEnum.ATTACK, StatEnum.SPECIAL_ATTACK, StatEnum.SPEED,
                         StatEnum.DEFENSE, StatEnum.SPECIAL_DEFENSE])
    amounts = jnp.array([shell, shell | berserk, shell, -shell.astype(jnp.int32), -shell.astype(jnp.int32)],
                        jnp.int32)
    state = stat_changes(state, defender_idx, indices, amounts)
    state = state.replace(event_context=previous)
    return jax.lax.cond(jnp.any(actual), after_hp_change, _keep_target, state, defender_idx)


def _keep_target(state, player):
    """Leave target items alone when no hit reached the Pokémon."""
    return state


def _identity(x):
    """Preserve the operand when a conditional effect is skipped."""
    return x
