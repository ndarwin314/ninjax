"""Batch gates for the switch, recharge, and action-checkpoint stage."""
from functools import partial

import jax
from jax import lax
import jax.numpy as jnp

from tools import benchmark_staged_step as staged
from tools.staged import staged_rare_gates as rare


def _checkpoint_batch(data):
    """Retain per-lane action eligibility within the batch checkpoint."""
    key, battle, branch = data
    return jax.vmap(rare._checkpoint_lane)(key, battle, branch)


def _keep_checkpoint(data):
    """Preserve state and key when the batch has no checkpoint."""
    return data[0], data[1]


def _dispatch(data, *, checkpoint):
    """Keep action callbacks and checkpoints in their original order."""
    metadata, key, battle = data
    state, prepared, work, replaced, valid, accepted, dispatch, branch, _ = metadata
    current, chosen, player, can_act, original, dancing, bound_slot, continuation_id, instructed = prepared
    key, battle = _dispatch_live(key, battle, player, dispatch, branch, checkpoint=checkpoint)
    completed = (current, key, battle, chosen, player, can_act, original, dancing,
                 bound_slot, continuation_id, instructed)
    return state, completed, work, replaced, valid, accepted


def _dispatch_live(key, battle, player, dispatch, branch, *, checkpoint):
    """Run the original gates using the live battle and dispatch operands."""
    operands = (key, battle, player, dispatch, branch)
    key, battle = lax.cond(jnp.any(branch == 1), rare._switch_batch, rare._keep_batch, operands)
    operands = (key, battle, player, dispatch, branch)
    key, battle = lax.cond(jnp.any(branch == 2), rare._recharge_batch, rare._keep_batch, operands)
    if checkpoint:
        key, battle = lax.cond(jnp.any((branch >= 0) & (branch < 2)), _checkpoint_batch,
                               _keep_checkpoint, (key, battle, branch))
    else:
        key, battle = _checkpoint_batch((key, battle, branch))
    return key, battle


def _compact_layout(tree):
    """Locate dispatch operands and the live result's insertion point."""
    metadata, _, _ = tree.children()
    state, prepared, work, replaced, valid, accepted, action, branch, release = metadata.children()
    prepared_fields = prepared.children()
    player = state.num_leaves + sum(field.num_leaves for field in prepared_fields[:2])
    action_start = metadata.num_leaves - action.num_leaves - branch.num_leaves - release.num_leaves
    indices = (*range(metadata.num_leaves, tree.num_leaves), player,
               *range(action_start, action_start + action.num_leaves + branch.num_leaves))
    # The split output moves all prepared fields after current behind the live result.
    prefix = state.num_leaves + prepared_fields[0].num_leaves
    # The final output order drops dispatch, branch and release.
    return indices, prefix, action_start


def _compact_flat(*values, operand_tree):
    """Return only the updated key and battle leaves."""
    operands = operand_tree.unflatten(values)
    return tuple(jax.tree.leaves(_dispatch_live(*operands, checkpoint=True)))


def _execute_compact(executable, *values, indices, prefix, action_start):
    """Reassemble the split-stage output from live results and caller inputs."""
    live = executable(*(values[index] for index in indices))
    return (*values[:prefix], *live, *values[prefix:action_start])


def compact_adapter(tree):
    """Build the full-ABI adapter for compact dispatch."""
    indices, prefix, action_start = _compact_layout(tree)
    return partial(_execute_compact, indices=indices, prefix=prefix, action_start=action_start)


def lower_compact_dispatch(values, tree):
    """Lower the checkpoint-gated split dispatch with no context outputs."""
    metadata, key, battle = tree.children()
    _, prepared, *_, action, branch, _ = metadata.children()
    operand_tree = jax.tree_util.treedef_tuple((key, battle, prepared.children()[2], action, branch))
    indices, *_ = _compact_layout(tree)
    return jax.jit(partial(_compact_flat, operand_tree=operand_tree)).lower(
        *(values[index] for index in indices))


def _flat(*values, tree, checkpoint):
    """Run the dispatch alternative under the saved flat ABI."""
    return tuple(jax.tree.leaves(_dispatch(jax.tree.unflatten(tree, values), checkpoint=checkpoint)))


def _fused_dispatch_retire(*values, tree):
    """Run the gated dispatch and complete eligible lanes in one executable."""
    dispatched = _dispatch(jax.tree.unflatten(tree, values), checkpoint=True)
    return tuple(jax.tree.leaves(jax.vmap(staged.retire_action)(dispatched)))


def lower_fused_dispatch(values, tree):
    """Lower dispatch and retirement using the original dispatch input tree."""
    return jax.jit(partial(_fused_dispatch_retire, tree=tree)).lower(*values)


def candidate_adapter(name, tree):
    """Return the original flat stage adapter."""
    if name not in ("actions", "checkpoint"):
        raise ValueError(name)
    return rare.candidate_adapter("dispatch_other", tree)


def lower_candidate(name, values, tree):
    """Lower the switch/recharge gates with an optional checkpoint check."""
    adapter = candidate_adapter(name, tree)
    return jax.jit(partial(_flat, tree=tree, checkpoint=name == "checkpoint")).lower(*values), adapter
