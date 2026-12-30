"""Screen a batch-wide skip for the six HP phases that follow status cures."""
from functools import lru_cache, partial

import jax
from jax import custom_batching, lax
import jax.numpy as jnp

from ninjax.battle import field, residuals, scheduler
from ninjax.enums.pokemon import Status
from tools import benchmark_staged_step as staged
from tools.staged import staged_field_gate_candidate as field_gate
from tools.staged import staged_rare_gates as rare


def after_cures_needed(state):
    """Conservatively detect any HP work or faint checkpoint in the group."""
    r = state.volatile_status.residuals
    status = state.active_field("status")
    possible = ((r.aqua_ring != 0) | (r.ingrain != 0) | (r.leech_seed != 0) |
                (r.curse != 0) | (status == Status.POISON) | (status == Status.TOXIC) |
                (status == Status.BURN))
    # A pending faint can change the winner or abilities even without an HP
    # change in this group. Keep the original phase checkpoints in that case.
    return jnp.any(state.pending_faints.pending) | ((state.winner < 0) & jnp.any(possible))


def _run_after_cures(data):
    """Reuse the original phase order and all six faint checkpoints."""
    state, order = data
    return residuals.run_hp_residual_group(state, order, residuals.ResidualHPGroup.AFTER_CURES)


def _keep(data):
    """Keep state when all phases and their checkpoints are idle."""
    return data[0]


def _broadcast_leaf(value, is_batched, *, axis_size):
    """Make a leading batch dimension explicit on unbatched operands."""
    return value if is_batched else jnp.broadcast_to(value, (axis_size, *jnp.shape(value)))


def _flat_after_cures(*values, tree):
    """Run the scalar gate with abstract-safe flat inputs and outputs."""
    data = jax.tree.unflatten(tree, values)
    result = lax.cond(after_cures_needed(data[0]), _run_after_cures, _keep, data)
    return tuple(jax.tree.leaves(result))


def _after_cures_batch(axis_size, in_batched, *values, tree):
    """Reduce eligibility once across lanes before entering the shared group."""
    batched = tuple(_broadcast_leaf(value, mapped, axis_size=axis_size)
                    for value, mapped in zip(values, in_batched, strict=True))
    data = jax.tree.unflatten(tree, batched)
    active = jax.vmap(after_cures_needed)(data[0])
    result = lax.cond(jnp.any(active), jax.vmap(_run_after_cures), _keep, data)
    leaves = tuple(jax.tree.leaves(result))
    return leaves, (True,) * len(leaves)


@lru_cache(maxsize=4)
def _batched_after_cures(tree):
    """Register a custom batch rule over array leaves for this input tree."""
    execute = custom_batching.custom_vmap(partial(_flat_after_cures, tree=tree))
    execute.def_vmap(partial(_after_cures_batch, tree=tree))
    return execute


def _after_cures(state, order):
    """Keep the BattleState reconstruction outside the custom batch boundary."""
    leaves, tree = jax.tree.flatten((state, order))
    return jax.tree.unflatten(jax.tree.structure(state), _batched_after_cures(tree)(*leaves))


def _run_group(state, order, group):
    """Specialize only the after-cures group in this candidate."""
    if group == residuals.ResidualHPGroup.AFTER_CURES:
        return _after_cures(state, order)
    return residuals.run_hp_residual_group(state, order, group)


def _finish_for_field(step_field):
    """Reuse the staged finish wrappers with a substituted field callback."""
    finish_turn = rare._clone_with_globals(scheduler._finish_turn, step_field=step_field)
    advance = rare._clone_with_globals(staged.finish_turn, _finish_turn=finish_turn)
    return jax.vmap(rare._clone_with_globals(staged.finish, finish_turn=advance))


_NORMAL = _finish_for_field(rare._clone_with_globals(field.step_field, run_hp_residual_group=_run_group))
_FAST = _finish_for_field(rare._clone_with_globals(rare._FAST_FIELD, run_hp_residual_group=_run_group))
_WITH_DELAYED = rare._clone_with_globals(rare._gated_finish, _original_finish=_NORMAL, _fast_finish=_FAST)
_FINISH_BATCH = rare._clone_with_globals(field_gate._finish_batch, _finish_with_delayed_gate=_WITH_DELAYED)


def _flat_candidate(*values, tree):
    """Keep the combined schedule's flattened finish ABI."""
    data = jax.tree.unflatten(tree, values)
    return tuple(jax.tree.leaves(_FINISH_BATCH(data, delayed=True)))


def lower_candidate(values, tree):
    """Lower the staged HP group candidate on genuine batched finish inputs."""
    return jax.jit(partial(_flat_candidate, tree=tree)).lower(*values)
