"""Batch-gated staged replay candidates for uncommon action and field work.

Inputs and outputs use the flattened ABI of the corresponding existing stage.
The delayed-hit fast path is isolated by cloning function globals, leaving
the production battle functions untouched.
"""
from functools import partial
from types import FunctionType

import jax
from jax import lax
import jax.numpy as jnp

from ninjax.battle import field, scheduler
from tools import benchmark_staged_step as staged


def _clone_with_globals(function, **overrides):
    """Copy a Python function with explicitly replaced global dependencies."""
    namespace = dict(function.__globals__)
    namespace.update(overrides)
    clone = FunctionType(function.__code__, namespace, function.__name__,
                         function.__defaults__, function.__closure__)
    clone.__kwdefaults__ = function.__kwdefaults__
    return clone


def _tick_without_due(key, state, order):
    """Decrement both timers when no position anywhere has a due hit."""
    pending = state.delayed_attacks
    pending = pending.replace(turns=jnp.maximum(0, pending.turns - 1))
    return key, state.replace(delayed_attacks=pending)


def _finish_without_due(data):
    """Run the normal finish stage with only delayed-hit impact removed."""
    return _FAST_FINISH(data)


# Cloning keeps source ownership and all scheduler/field ordering unchanged.
_FAST_FIELD = _clone_with_globals(field.step_field, resolve_delayed_attacks=_tick_without_due)
_FAST_FINISH_TURN = _clone_with_globals(scheduler._finish_turn, step_field=_FAST_FIELD)
_FAST_ADVANCE_FINISH = _clone_with_globals(staged.finish_turn, _finish_turn=_FAST_FINISH_TURN)
_FAST_FINISH = _clone_with_globals(staged.finish, finish_turn=_FAST_ADVANCE_FINISH)


def _original_finish(data):
    """Run ordered impact resolution if any lane has a due position."""
    return jax.vmap(staged.finish)(data)


def _fast_finish(data):
    """Tick countdowns across a batch containing no due positions."""
    return jax.vmap(_finish_without_due)(data)


def _gated_finish(data):
    """Select one batch-wide delayed-hit route without changing finish gates."""
    state, _, _, _ = data
    any_due = jnp.any(state.battle.delayed_attacks.turns == 1)
    return lax.cond(any_due, _original_finish, _fast_finish, data)


def _switch_lane(key, state, player, action, selected):
    """Apply a switch only for its selected scalar action lane."""
    switch = partial(staged.action_engine._execute_switch_callback,
                     player_index=player, action=action)
    return lax.cond(selected, switch, staged.scheduler._keep_key_state, key, state)


def _recharge_lane(key, state, player, selected):
    """Spend a recharge only for its selected scalar action lane."""
    recharge = partial(staged.action_engine._spend_recharge_callback, player_index=player)
    return lax.cond(selected, recharge, staged.scheduler._keep_key_state, key, state)


def _switch_batch(data):
    """Execute the switch branch on the lanes selected by the action."""
    key, state, player, action, branch = data
    return jax.vmap(_switch_lane)(key, state, player, action, branch == 1)


def _recharge_batch(data):
    """Execute the recharge branch on the lanes selected by the action."""
    key, state, player, _, branch = data
    return jax.vmap(_recharge_lane)(key, state, player, branch == 2)


def _keep_batch(data):
    """Keep keys and states when no lane selects the gated callback."""
    return data[0], data[1]


def _checkpoint_lane(key, state, branch):
    """Run the normal post-action checkpoint for move and switch lanes."""
    return lax.cond((branch >= 0) & (branch < 2), staged.action_engine._action_checkpoint,
                    staged.scheduler._keep_key_state, key, state)


def _gated_dispatch_other(data):
    """Gate switch and recharge separately while retaining every checkpoint."""
    metadata, key, battle = data
    state, prepared, work, finished_replacement, valid, accepted, dispatch, branch, _ = metadata
    current, chosen, player, can_act, original, dancing, bound_slot, continuation_id, instructed = prepared
    operands = (key, battle, player, dispatch, branch)
    key, battle = lax.cond(jnp.any(branch == 1), _switch_batch, _keep_batch, operands)
    operands = (key, battle, player, dispatch, branch)
    key, battle = lax.cond(jnp.any(branch == 2), _recharge_batch, _keep_batch, operands)
    key, battle = jax.vmap(_checkpoint_lane)(key, battle, branch)
    completed = (current, key, battle, chosen, player, can_act, original, dancing,
                 bound_slot, continuation_id, instructed)
    return state, completed, work, finished_replacement, valid, accepted


def _flat_candidate(*values, name, tree):
    """Reconstruct the staged inputs, execute the gate, and return flat leaves."""
    data = jax.tree.unflatten(tree, values)
    result = _gated_finish(data) if name == "finish" else _gated_dispatch_other(data)
    return tuple(jax.tree.leaves(result))


def candidate_adapter(name, tree):
    """Return the original flattened ABI adapter for a saved executable."""
    if name not in ("finish", "dispatch_other"):
        raise ValueError("name must be finish or dispatch_other")
    return _execute_flat


def _execute_flat(executable, *values):
    """Submit a compiled candidate through the original flat stage ABI."""
    return executable(*values)


def lower_candidate(name, values, tree):
    """Lower the requested batch gate with its exact original stage inputs."""
    adapter = candidate_adapter(name, tree)
    function = partial(_flat_candidate, name=name, tree=tree)
    return jax.jit(function).lower(*values), adapter
