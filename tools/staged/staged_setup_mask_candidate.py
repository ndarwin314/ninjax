"""Append the batch move predicate to the staged setup-action executable."""

from functools import partial

import jax
import jax.numpy as jnp

from tools import benchmark_staged_step as staged
from tools.staged import staged_route_commit as route_commit


def _flat_setup(*values, tree, check_work):
    """Prepare lanes and return the original leaves plus the scheduler flags."""
    inputs = jax.tree.unflatten(tree, values)
    result = jax.vmap(staged.setup_action)(inputs)
    metadata, _, _ = result
    branch = metadata[-2]
    flag = jnp.any(branch == 0)
    if check_work:
        flag = flag.astype(jnp.int32) + 2 * jnp.any(metadata[2]).astype(jnp.int32)
    return (*jax.tree.leaves(result), flag)


def _execute_flat(executable, *values):
    """Return every setup output leaf followed by the batch move predicate."""
    return executable(*values)


def split_move_flag(result):
    """Separate a setup executable result into its original leaves and flag."""
    return result[:-1], result[-1]


def candidate_adapter(name, tree):
    """Provide the setup-stage adapter while retaining the appended flag."""
    if name not in ("setup_action", "setup_idle"):
        raise ValueError(name)
    return _execute_flat


def lower_candidate(name, values, tree):
    """Lower setup and its scalar move predicate with the saved input tree."""
    adapter = candidate_adapter(name, tree)
    function = partial(_flat_setup, tree=tree, check_work=name == "setup_idle")
    return jax.jit(function).lower(*values), adapter


def lower_compact_candidate(values, tree, audit=None):
    """Bypass forwarded setup leaves while preserving both scheduler flags."""
    function = partial(_flat_setup, tree=tree, check_work=True)
    return route_commit.lower_outputs(function, values, audit)
