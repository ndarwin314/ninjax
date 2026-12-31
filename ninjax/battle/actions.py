"""Prepare and execute one move, switch or continuation action."""
from functools import partial

import chex
import jax.lax
import jax.numpy as jnp
from jax import lax, random

from ninjax.ability_effects import update_ability_cures
from ninjax.battle.interruptions import before_move
from ninjax.battle.switching import swap_out
from ninjax.battle.types import ActionType, BattleAction, Transformation
from ninjax.enums.moves import MoveResult
from ninjax.moves.execution import continuation_move, continuation_slot, move_interrupted, move_used
from ninjax.moves.locked import clear_lock, interrupt_lock
from ninjax.records.events import Cause, EventBuffer, EventKind, emit
from ninjax.records.hits import HitOutcome, HitResults
from ninjax.restrictions import gravity_blocks_move, move_blocked_at_execution, resolve_move
from ninjax.side.faint_effects import clear_destiny_bond, resolve_faints
from ninjax.side.state import BattleState, BattleWithWriter
from ninjax.side.trapping import voluntary_switch_blocked
from ninjax.side.updates import update_active_fields


def _prepare_selected_callback(k, s, p, i, *, is_tera):
    """Prepare the selected slot with its bound transformation request."""
    return _prepare_selected_action(k, s, p, i, is_tera)


def _prepare_selected_or_continued(k, s, p, i, *, continued, is_tera):
    """Choose new-selection bookkeeping or release an already charged move."""
    return lax.cond(continued,
                _prepare_charge_release,
                partial(_prepare_selection_or_dance, is_tera=is_tera),
                k, s, p, i)


def _prepare_selection_or_dance(key, state, player, index, *, is_tera):
    """External dances skip selection and Encore, but still count an action."""
    return lax.cond(state.volatile_status.queued_move.dancer_execution[player, 0],
        _prepare_dancer_action, partial(_prepare_selected_callback, is_tera=is_tera),
        key, state, player, index)


def _prepare_dancer_action(key, state, player, index):
    """Count a copied dance without selecting a move or spending PP."""
    v = state.volatile_status
    history = v.move_history
    state = state.replace(volatile_status=v.replace(move_history=history.replace(
        active_move_actions=history.active_move_actions.at[player, 0].add(1))))
    return key, state, jnp.asarray(index, jnp.int32), jnp.bool_(False)


def _execute_prepared_move(k, s, p, i, *, continued, struggle):
    """Execute the prepared selection, charge release or forced Struggle."""
    return move_used(k, s, p, i, continued, struggle)


def _execute_ordinary_callback(k, b, *, action, player_index, switch_committed):
    """Dispatch the bound ordinary action after transformation validation."""
    return _ordinary_action(k, b, action, player_index, switch_committed=switch_committed)


def _keep_key_state(k, b):
    """Preserve battle state and PRNG key when the actor does not execute."""
    return (k, b)


def _execute_switch_callback(k, s, *, player_index, action):
    """Execute the selected switch without a transformation."""
    return _switch_before_checkpoint(k, s, player_index, action.index)


def _spend_recharge_callback(k, s, *, player_index):
    """Consume the bound player's forced recharge action."""
    return _spend_recharge(k, s, player_index)


def _execute_move_callback(k, s, *, player_index, action, release):
    """Attempt the selected move or release using the shared move pipeline."""
    return _move_before_checkpoint(k, s, player_index, action.index, False, release)


def _action_checkpoint(key, state):
    """Resolve pending faints and ability cures after a move or switch."""
    return key, update_ability_cures(resolve_faints(state))


def decode_action(action):
    # takes int in [0, 15) and returns a tuple of is_move, index, is_tera
    # index is a move index in [0,4) if action is a move, and in [0,6) if its a switch
    # if is_move == False then the third index should be ignored
    """Decode legacy move, switch, transformation and no-op action columns."""
    is_move_action = jnp.less(action, 8)
    move_index = action % 4
    is_tera = (action >= 4) & (action < 8)
    switch_index = action - 8
    index = move_index * is_move_action + switch_index * (1 - is_move_action)
    is_no_op = jnp.equal(action, 14)
    return is_move_action, index, is_tera, is_no_op


def step_move(
    key: chex.PRNGKey,
    state: BattleState,
    player_idx: int | jax.Array,
    index: int | jax.Array,
    is_tera: bool | jax.Array, continued=False) -> tuple[jax.Array, BattleState]:
    """Resolve one move action through the post-move faint and ability updates."""
    key, state = _move_before_checkpoint(key, state, player_idx, index, is_tera, continued)
    return _action_checkpoint(key, state)


def _move_before_checkpoint(key, state, player_idx, index, is_tera, continued=False):
    """Resolve a move up to the faint and ability-cure checkpoint."""
    struggle = ~jnp.asarray(continued) & (index == 4)
    key, state, index, restriction_blocked = lax.cond(struggle,
        _prepare_struggle_action,
        partial(_prepare_selected_or_continued, continued=continued, is_tera=is_tera), key, state, player_idx, index)
    selected_move = continuation_move(state, player_idx, jnp.where(continued, state.event_context.move_id, 0), index)
    restriction_blocked |= ~struggle & move_blocked_at_execution(state, player_idx, selected_move)
    # Focus Punch's preparation is disrupted before PP payment when the user
    # took qualifying damage from an earlier queued action.
    restriction_blocked |= ((selected_move.identifier[0] == 264) &
                            state.volatile_status.queued_move.focus_lost[player_idx, 0])
    sleep_usable = (selected_move.identifier[0] == 214) | (selected_move.identifier[0] == 173)
    key, state, is_interrupted = before_move(key, state, player_idx, restriction_blocked=restriction_blocked,
        defrost_move=selected_move.defrost & ~struggle, sleep_usable=sleep_usable & ~jnp.asarray(continued) & ~struggle)
    key, state = jax.lax.cond(
        is_interrupted.reshape(()), partial(move_interrupted, move=selected_move, struggle=struggle),
        partial(_execute_prepared_move, continued=continued, struggle=struggle),
        key, state, player_idx, index)
    # Forced sequences use their own interruption and expiry policies.
    key, state = jax.lax.cond(is_interrupted.reshape(()) & continued &
        (state.volatile_status.continuation.locked.move_id[player_idx, 0] != 0),
        partial(interrupt_lock, player=player_idx), _keep_key_state, key, state)
    # The release may hit, miss or be interrupted; in every case the user
    # becomes targetable again once that action has ended.
    v = state.volatile_status
    state = state.replace(volatile_status=v.replace(continuation=v.continuation.replace(semi_invulnerability=
        v.continuation.semi_invulnerability.at[player_idx, 0].set(jnp.where(continued, 0, v.continuation.semi_invulnerability[player_idx, 0])))))
    # Protection has its own outcome and does not count as a failed attempt.
    result = state.hit_results[0].outcome
    failed = is_interrupted | (result == HitOutcome.MISS) | (result == HitOutcome.IMMUNE) | (result == HitOutcome.FAILED) | (result == HitOutcome.BLOCKED)
    failed = jnp.where(struggle, is_interrupted, failed)
    v = state.volatile_status
    # The outer call succeeds once it selects a move. The hit result belongs
    # to the selected move and can still record its miss, immunity, or failure.
    caller = selected_move.identifier[0]
    called = ((caller == 214) & v.called_move.sleep_talk_succeeded[player_idx, 0]) | (
        ((caller == 118) | (caller == 383)) & (v.called_move.called_move_id[player_idx, 0] != 0))
    failed &= ~((~struggle & ~jnp.asarray(continued) & ~is_interrupted) & called)
    state = state.replace(volatile_status=v.replace(move_history=v.move_history.replace(move_result=v.move_history.move_result.at[player_idx, 0].set(jnp.where(failed, MoveResult.FAILED, MoveResult.SUCCEEDED)))))
    return key, state


def _prepare_struggle_action(key, state, player, unused_index):
    """Count a forced attempt without applying Encore or paying move-slot PP."""
    # Struggle ends any repeat lock, including Uproar.
    state = clear_lock(state, player)
    v = state.volatile_status
    state = state.replace(volatile_status=v.replace(move_history=v.move_history.replace(active_move_actions=v.move_history.active_move_actions.at[player, 0].add(1))))
    return key, state, jnp.int32(0), jnp.bool_(False)


def _prepare_selected_action(key, state, player_idx, index, is_tera):
    """Resolve Encore, priority and transformation for a newly selected move."""

    original_index = index
    v = state.volatile_status
    index, restriction_blocked = resolve_move(
        state.active_move_field('identifier', player_idx)[:, 0], state.active_move_field('move_type', player_idx)[:, 0],
        state.active_move_field('current_pp', player_idx)[:, 0], index,
        disabled_move_id=v.restrictions.disabled_move_id[player_idx, 0],
        disable_turns=v.restrictions.disable_turns[player_idx, 0],
        taunt_turns=v.restrictions.taunt_turns[player_idx, 0],
        encore_move_id=v.restrictions.encore_move_id[player_idx, 0],
        encore_turns=v.restrictions.encore_turns[player_idx, 0],
        gravity_duration=state.gravity_duration)
    v = v.replace(move_history=v.move_history.replace(active_move_actions=v.move_history.active_move_actions.at[player_idx, 0].add(1)))
    # Encore replaces an already ordered action without changing its priority.
    priority = jnp.where(v.queued_move.queued_priority_valid[player_idx, 0], v.queued_move.queued_priority[player_idx, 0],
                         state.active_move_field('priority', player_idx)[original_index, 0])
    state = state.replace(volatile_status=v.replace(
        queued_move=v.queued_move.replace(
            queued_priority=v.queued_move.queued_priority.at[player_idx, 0].set(priority),
            encore_overridden=v.queued_move.encore_overridden.at[player_idx, 0].set(index != original_index))))
    return key, state, jnp.asarray(index, jnp.int32), restriction_blocked


def _prepare_charge_release(key, state, player, unused_index):
    """Clear the stored charge and ignore Encore/PP while honoring Disable."""

    v = state.volatile_status
    charging = v.continuation.charging_move_id[player, 0]
    identifier = jnp.where(charging != 0, charging, v.continuation.locked.move_id[player, 0])
    index = continuation_slot(state, player, identifier)
    selected = continuation_move(state, player, identifier, index)
    state = state.replace(
        hit_results=HitResults.empty(),
        event_context=state.event_context.replace(move_id=identifier),
        volatile_status=v.replace(
            move_history=v.move_history.replace(active_move_actions=v.move_history.active_move_actions.at[player, 0].add(1)),
            continuation=v.continuation.replace(
                charging_move_id=v.continuation.charging_move_id.at[player, 0].set(0),
                charge_target_side=v.continuation.charge_target_side.at[player, 0].set(0),
                charge_target_position=v.continuation.charge_target_position.at[player, 0].set(0)),
            queued_move=v.queued_move.replace(encore_overridden=v.queued_move.encore_overridden.at[player, 0].set(False))))
    state = emit(state, EventKind.CONDITION, player, detail=14, before=identifier, after=0)
    blocked = (identifier == 0) | (selected.identifier[0] != identifier) | (
        (v.restrictions.disable_turns[player, 0] > 0) & (v.restrictions.disabled_move_id[player, 0] == identifier)) | (
        gravity_blocks_move(identifier, state.gravity_duration))
    return key, state, index, blocked


def step_switch(
    key: chex.PRNGKey,
    state: BattleWithWriter,
    player_index: int | jax.Array,
    index: int | jax.Array,
    is_tera: bool | jax.Array
) -> tuple[jax.Array, BattleWithWriter]:
    """Advance the action key and execute the selected switch with a separate key."""
    key, state = _switch_before_checkpoint(key, state, player_index, index)
    return _action_checkpoint(key, state)


def step_switch_with_writer(
    key, battle: BattleState, writer: EventBuffer, player_index, index, is_tera=False,
) -> tuple[jax.Array, BattleState, EventBuffer]:
    """Execute a standalone switch and return its core and writer separately."""
    key, result = step_switch(key, battle.with_writer(writer), player_index, index, is_tera)
    core, events = result.split()
    return key, core, events


def _switch_before_checkpoint(key, state, player_index, index):
    """Execute a switch up to the faint and ability-cure checkpoint."""
    key, switch_key = random.split(key)
    transfer = state.switch_transfer[player_index]
    state = state.replace(switch_transfer=state.switch_transfer.at[player_index].set(0))
    return key, swap_out(switch_key, state, player_index, index, transfer)


def step_action(
    key: chex.PRNGKey,
    state: BattleWithWriter,
    action: int | jax.Array | BattleAction,
    player_index: int | jax.Array,
    *, switch_committed=False,
) -> tuple[jax.Array, BattleWithWriter]:
    """Execute a choice, validating new voluntary switches against trapping.

    Schedulers pass a static `switch_committed=True` after validating both
    switch choices against the same starting state.
    """
    if not isinstance(action, BattleAction):
        action = BattleAction.from_legacy(action)
    state = state.replace(
        event_context=state.event_context.replace(
            source=jnp.asarray(player_index, jnp.int32),
            cause=jnp.int32(Cause.MOVE),
            move_id=jnp.int32(0)))
    return lax.cond(action.transformation == Transformation.NONE,
        partial(_execute_ordinary_callback, action=action, player_index=player_index,
                switch_committed=switch_committed),
        _keep_key_state, key, state)


def step_action_with_writer(key, battle: BattleState, writer: EventBuffer, action, player_index,
                            *, switch_committed=False) -> tuple[jax.Array, BattleState, EventBuffer]:
    """Execute a standalone choice with separate core and writer operands."""
    key, result = step_action(key, battle.with_writer(writer), action, player_index,
                              switch_committed=switch_committed)
    core, events = result.split()
    return key, core, events


def _ordinary_action(key, state, action, player_index, *, switch_committed=False):
    """Dispatch an attack, charge release, switch, recharge or explicit no-op."""
    v = state.volatile_status
    continued = action.move_type == ActionType.CONTINUED
    release = continued & ~v.continuation.recharging[player_index, 0] & (
        (v.continuation.charging_move_id[player_index, 0] != 0) |
        (v.continuation.locked.move_id[player_index, 0] != 0))
    switching = action.move_type == ActionType.SWITCH
    if not switch_committed:
        switching &= ~voluntary_switch_blocked(state)[player_index]
    # A charge release uses the move path; other continuations only recharge.
    branch = jnp.select(
        ((action.move_type == ActionType.ATTACK) | release,
         switching,
         continued & v.continuation.recharging[player_index, 0]),
        (0, 1, 2), default=3)
    key, state = lax.switch(branch,
        (partial(_execute_move_callback, player_index=player_index, action=action, release=release),
         partial(_execute_switch_callback, player_index=player_index, action=action),
         partial(_spend_recharge_callback, player_index=player_index), _keep_key_state), key, state)
    # Recharge, no-op and blocked switches did not reach this checkpoint.
    return lax.cond(branch < 2, _action_checkpoint, _keep_key_state, key, state)


def step_continued(key, state, player):
    """Spend recharge or attempt the stored charge move without another PP cost."""
    action = BattleAction(jnp.int32(0), jnp.int32(ActionType.CONTINUED))
    return _ordinary_action(key, state, action, player, switch_committed=True)


def _spend_recharge(key, state, player):
    """Spend recharge before sleep, freeze, flinch, confusion or paralysis."""

    state = clear_destiny_bond(state, player)
    v = state.volatile_status
    state = state.replace(hit_results=HitResults.empty(), volatile_status=v.replace(
        move_history=v.move_history.replace(
            active_move_actions=v.move_history.active_move_actions.at[player, 0].add(1),
            move_result=v.move_history.move_result.at[player, 0].set(MoveResult.SKIPPED)),
        continuation=v.continuation.replace(recharging=v.continuation.recharging.at[player, 0].set(False))))
    return key, emit(state, EventKind.CONDITION, player, detail=15, before=1, after=0)
