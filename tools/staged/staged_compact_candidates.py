"""Compact flat boundaries for staged damage and hit-finalization benchmarks.

Both adapters accept and return the original flat stage ABI. The caller retains
unchanged context leaves while compiled functions receive only used operands.
"""
from functools import partial

import jax

from tools import benchmark_staged_step as staged
from tools.staged.staged_route_experiments import _compact_flat_layout, _run_compact, _selected_inputs


def _compact_damage(*values, input_tree):
    """Run the original per-lane damage gate on compact batched operands."""
    inputs = jax.tree.unflatten(input_tree, values)
    result = _run_compact(inputs, kind="damage")
    return tuple(jax.tree.leaves(result))


def _finalize_lane(route, key, state):
    """Run hit finalization with the move context retained by the caller."""
    _, key, state = staged.finalize_hit(((None, route), key, state))
    return key, state


def _compact_finalize_hit(*values, input_tree):
    """Finalize the hit using rollback snapshots and the live key and state."""
    route, key, state = jax.tree.unflatten(input_tree, values)
    result = jax.vmap(_finalize_lane)(route, key, state)
    return tuple(jax.tree.leaves(result))


def _layout(name, tree):
    """Return the input indices and output prefix size for the chosen stage."""
    if name == "damage":
        return _compact_flat_layout(tree)
    if name == "finalize_hit":
        context, _, _ = tree.children()
        move_context, _ = context.children()
        prefix_size = move_context.num_leaves
        return tuple(range(prefix_size, tree.num_leaves)), prefix_size
    raise ValueError("name must be damage or finalize_hit")


def _execute_compact(executable, *values, indices, prefix_size):
    """Submit selected operands and restore the untouched output prefix."""
    selected = tuple(values[index] for index in indices)
    return values[:prefix_size] + tuple(executable(*selected))


def candidate_adapter(name, tree):
    """Build a flat ABI adapter for a compiled or reloaded candidate."""
    indices, prefix_size = _layout(name, tree)
    return partial(_execute_compact, indices=indices, prefix_size=prefix_size)


def lower_candidate(name, values, tree):
    """Lower a compact stage from the original batched flat input leaves.

    The returned adapter accepts the compiled executable and the original
    flat inputs. The damage candidate keeps the original lane predicate and
    passes it to the inner hit loop, without adding a batch-wide gate.
    """
    indices, _ = _layout(name, tree)
    data = jax.tree.unflatten(tree, values)
    if name == "damage":
        compact = _selected_inputs(data)
        function = _compact_damage
    else:
        context, key, state = data
        compact = (context[1], key, state)
        function = _compact_finalize_hit
    _, compact_tree = jax.tree.flatten(compact)
    selected = tuple(values[index] for index in indices)
    lowered = jax.jit(partial(function, input_tree=compact_tree)).lower(*selected)
    return lowered, candidate_adapter(name, tree)
