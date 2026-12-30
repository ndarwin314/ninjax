"""Batch-wide gating for the staged end-of-turn field callback."""

from functools import partial

import jax
from jax import lax
import jax.numpy as jnp

from ninjax.battle import scheduler
from tools import benchmark_staged_step as staged
from tools.staged import staged_event_donation as donation
from tools.staged import staged_rare_gates as rare


# The advance-turn tail still updates replacement and reveal state when the
# field callback is skipped. Cloning its global callback keeps that tail shared.
_NO_FIELD_ADVANCE = rare._clone_with_globals(
    staged.finish_turn, _finish_turn=scheduler._keep_episode
)
_NO_FIELD_FINISH = rare._clone_with_globals(
    staged.finish, finish_turn=_NO_FIELD_ADVANCE
)


def field_eligible(data):
    """Return the per-lane predicate that permits end-of-turn field work."""
    state, finished_replacement, _, accepted = data
    return (
        accepted
        & (state.cursor == 2)
        & (state.battle.instruct_request.player < 0)
        & (state.battle.winner < 0)
        & ~jnp.any(state.acting_player_mask, axis=-1)
        & ~finished_replacement
    )


def _finish_all(data):
    """Run the ordinary finish stage on every lane."""
    return jax.vmap(staged.finish)(data)


def _finish_with_delayed_gate(data):
    """Run the existing delayed-impact gate when field work is eligible."""
    return rare._gated_finish(data)


def _finish_without_field(data):
    """Keep the finish tail while omitting the unreachable field callback."""
    return jax.vmap(_NO_FIELD_FINISH)(data)


def _finish_batch(data, *, delayed):
    """Skip field work only when the batch has no eligible finish lane."""
    on_field = _finish_with_delayed_gate if delayed else _finish_all
    return lax.cond(jnp.any(field_eligible(data)), on_field, _finish_without_field, data)


def _flat_candidate(*values, tree, delayed):
    """Execute the batch predicate with the saved flattened stage interface."""
    data = jax.tree.unflatten(tree, values)
    result = _finish_batch(data, delayed=delayed)
    return tuple(jax.tree.leaves(result))


def _execute_flat(executable, *values):
    """Forward the original flattened stage operands to the executable."""
    return executable(*values)


def _execute_donated(executable, *values, donated):
    """Protect other operands if the runtime deduplicated event buffers."""
    return executable(*donation.unique_inputs(values, donated))


def candidate_adapter(name, tree):
    """Provide the original finish-stage adapter for a saved executable."""
    if name not in ("finish", "finish_delayed"):
        raise ValueError("name must be finish or finish_delayed")
    return _execute_flat


def lower_candidate(name, values, tree):
    """Lower a gated finish stage using the exact saved stage input tree."""
    adapter = candidate_adapter(name, tree)
    function = partial(_flat_candidate, tree=tree, delayed=name == "finish_delayed")
    setting = donation.mode("finish")
    donate = donation.indices(tree.unflatten(values), setting)
    if donate:
        adapter = partial(_execute_donated, donated=donate)
    return jax.jit(function, donate_argnums=donate).lower(*values), adapter
