"""Experimental batch gates and compact boundaries for staged hit routing.

The helpers take the flat input and tree definition produced by the staged
runner. Compact candidates retain unchanged context with their caller.
"""
from functools import partial

import jax
from jax import lax
import jax.numpy as jnp

from ninjax.moves import routing
from tools import benchmark_staged_step as staged
from tools.staged import staged_pending_events


def _selected_inputs(data):
    """Extract the dynamic route operands from one batched stage input."""
    context, key, state = data
    route = context[1]
    player, delayed, effects, ready = route[3], *route[6:9]
    move, branch, stat, boost, forced, _ = route[-1]
    return key, state, player, move, stat, boost, delayed, effects, ready, branch, forced


def _eligible(kind, delayed, effects, ready, branch, forced):
    """Identify lanes whose damage or status callback would execute."""
    selected = effects & ~delayed & ready
    if kind == "damage":
        return selected & (branch == 0)
    return selected & (branch == 1) & ~forced


def _batched_stage(data, *, kind):
    """Execute the existing scalar stage across every lane."""
    stage = staged.damage if kind == "damage" else staged.status
    return jax.vmap(stage)(data)


def _identity(data):
    """Preserve a batch with no eligible route."""
    return data


def _gated_full(*values, input_tree, kind):
    """Gate the existing vmapped stage with one scalar batch predicate."""
    data = jax.tree.unflatten(input_tree, values)
    _, _, _, _, _, _, delayed, effects, ready, branch, forced = _selected_inputs(data)
    eligible = _eligible(kind, delayed, effects, ready, branch, forced)
    result = lax.cond(jnp.any(eligible), partial(_batched_stage, kind=kind), _identity, data)
    return tuple(jax.tree.leaves(result))


def _lane_with_writer(key, battle, events, player, move, stat, boost, selected, *, kind, scalar_stats=False):
    """Route one core and explicit writer, returning their updated values separately."""
    callback = (partial(routing.do_damaging_move, hit_loop_eligible=selected, scalar_stats=scalar_stats)
                if kind == "damage" else routing._status_move_effects)
    key, result = lax.cond(selected, callback, routing._skip_hit_effects,
                           key, battle.with_writer(events), player, move, stat, boost)
    return key, result.core(), result.events


def _lane(key, state, player, move, stat, boost, selected, *, kind, scalar_stats=False):
    """Adapt the flattened staged pair to explicit route operands."""
    key, battle, events = _lane_with_writer(key, state.core(), state.events, player, move, stat, boost,
                                             selected, kind=kind, scalar_stats=scalar_stats)
    return key, battle.with_writer(events)


def _run_compact(data, *, kind, scalar_stats=False):
    """Run the selected callback across batched live operands."""
    key, state, player, move, stat, boost, delayed, effects, ready, branch, forced = data
    selected = _eligible(kind, delayed, effects, ready, branch, forced)
    return jax.vmap(partial(_lane, kind=kind, scalar_stats=scalar_stats))(key, state, player, move, stat, boost, selected)


def _skip_compact(data):
    """Preserve the key and state when no lane needs this callback."""
    return data[0], data[1]


def _run_masked_route(data, enabled, *, kind, scalar_stats=False):
    """Run the selected callback only for the supplied lanes."""
    key, state, player, move, stat, boost = data[:6]
    return jax.vmap(partial(_lane, kind=kind, scalar_stats=scalar_stats))(
        key, state, player, move, stat, boost, enabled)


def _gather_masked_status(data, enabled, *, capacity):
    """Gather selected local writers and restore only valid compacted lanes."""
    count = jnp.sum(enabled, dtype=jnp.int32)
    width = enabled.shape[0]
    indices = jnp.nonzero(enabled, size=capacity, fill_value=0)[0]
    gathered = jax.tree.map(lambda x: x[indices], data)
    live = jnp.arange(capacity) < count
    key, state = _run_masked_route(gathered, live, kind='status')
    scatter_indices = jnp.where(live, indices, width)
    return jax.tree.map(lambda original, updated: original.at[scatter_indices].set(updated, mode='drop'),
                        data[:2], (key, state))


def _execute_masked_status(data, enabled, *, capacity):
    """Execute selected lanes with a full-width fallback when the bucket fills."""
    count = jnp.sum(enabled, dtype=jnp.int32)
    return lax.cond(count > capacity, partial(_run_masked_route, kind='status'),
                    partial(_gather_masked_status, capacity=capacity), data, enabled)


def _gather_status(data, *, capacity):
    """Gather eligible lanes and scatter valid results back to their original positions."""
    _, _, _, _, _, _, delayed, effects, ready, branch, forced = data
    selected = _eligible('status', delayed, effects, ready, branch, forced)
    count = jnp.sum(selected, dtype=jnp.int32)
    width = selected.shape[0]
    indices = jnp.nonzero(selected, size=capacity, fill_value=0)[0]
    gathered = jax.tree.map(lambda x: x[indices], data)
    key, state = _run_compact(gathered, kind='status')
    scatter_indices = jnp.where(jnp.arange(capacity) < count, indices, width)
    return jax.tree.map(lambda original, updated: original.at[scatter_indices].set(updated, mode='drop'),
                        data[:2], (key, state))


def compact_status(data, *, capacity):
    """Use a fixed-size compact batch with exact full-width overflow fallback."""
    _, _, _, _, _, _, delayed, effects, ready, branch, forced = data
    selected = _eligible('status', delayed, effects, ready, branch, forced)
    if staged_pending_events.ENABLED:
        return staged_pending_events.run_pending_route(
            data, selected, execute=partial(_execute_masked_status, capacity=capacity))
    count = jnp.sum(selected, dtype=jnp.int32)
    return lax.cond(count > capacity,
                    partial(_run_compact, kind='status'),
                    partial(_gather_status, capacity=capacity), data)


def _gated_compact(*values, input_tree, kind, scalar_stats=False, status_capacity=0):
    """Gate a compact executable that returns only the updated key and state."""
    data = jax.tree.unflatten(input_tree, values)
    _, _, _, _, _, _, delayed, effects, ready, branch, forced = data
    selected = _eligible(kind, delayed, effects, ready, branch, forced)
    if status_capacity:
        callback = partial(compact_status, capacity=status_capacity)
    elif staged_pending_events.ENABLED:
        callback = partial(_pending_full_route, selected=selected, kind=kind, scalar_stats=scalar_stats)
    else:
        callback = partial(_run_compact, kind=kind, scalar_stats=scalar_stats)
    if staged_pending_events.ENABLED:
        result = callback(data)
    else:
        result = lax.cond(jnp.any(selected), callback, _skip_compact, data)
    return tuple(jax.tree.leaves(result))


def _pending_full_route(data, *, selected, kind, scalar_stats):
    """Run full-width damage or status with a bounded writer and replay."""
    return staged_pending_events.run_pending_route(
        data, selected, execute=partial(_run_masked_route, kind=kind, scalar_stats=scalar_stats))


def _execute_full(executable, *values):
    """Execute a full-boundary candidate with the original flattened ABI."""
    return executable(*values)


def _execute_compact(executable, *values, selected_indices, context_size):
    """Execute live operands and restore the unchanged flattened context."""
    compact_values = tuple(values[index] for index in selected_indices)
    output = executable(*compact_values)
    return values[:context_size] + tuple(output)


def _leaf_indices(tree, path):
    """Return the contiguous flat indices belonging to a tuple child path."""
    start = 0
    for index in path:
        children = tree.children()
        start += sum(child.num_leaves for child in children[:index])
        tree = children[index]
    return range(start, start + tree.num_leaves)


def _compact_flat_layout(input_tree):
    """Map compact operands and output context to the original flat ABI.

    The input tree is the recorded PyTreeDef for ``(context, key, state)``.
    Its structure is static, so derive the mapping once when the adapter is
    constructed and keep the timed replay on tuples of array leaves.
    """
    route = (0, 1)
    hit = (*route, 9)
    # Match the operand order in _selected_inputs.
    paths = ((1,), (2,), (*route, 3), (*hit, 0), (*hit, 2), (*hit, 3),
             (*route, 6), (*route, 7), (*route, 8), (*hit, 1), (*hit, 4))
    selected_indices = tuple(index for path in paths for index in _leaf_indices(input_tree, path))
    return selected_indices, input_tree.children()[0].num_leaves


def _check_options(kind, variant):
    """Reject labels that would otherwise select an unintended route."""
    if kind not in ("damage", "status"):
        raise ValueError("kind must be damage or status")
    if variant not in ("gated", "gated_compact"):
        raise ValueError("variant must be gated or gated_compact")


def route_adapter(kind, variant, input_tree):
    """Build an adapter for an existing compiled or reloaded candidate."""
    _check_options(kind, variant)
    if variant == "gated":
        return _execute_full
    selected_indices, context_size = _compact_flat_layout(input_tree)
    return partial(_execute_compact, selected_indices=selected_indices, context_size=context_size)


def route_eligible_mask(kind, input_tree, *values):
    """Return the vector of lanes eligible for a route in an untimed audit."""
    if kind not in ("damage", "status"):
        raise ValueError("kind must be damage or status")
    data = jax.tree.unflatten(input_tree, values)
    _, _, _, _, _, _, delayed, effects, ready, branch, forced = _selected_inputs(data)
    return _eligible(kind, delayed, effects, ready, branch, forced)


def lower_route_candidate(kind, variant, values, input_tree, *, scalar_stats=False, donate=False,
                          status_capacity=0):
    """Lower a route candidate and return its adapter and exact flat inputs.

    The tree describes a batched (context, key, state) tuple. The adapter
    accepts a compiled executable and original flat stage inputs, then returns
    the original flattened stage output.
    """
    _check_options(kind, variant)
    if status_capacity and (kind != "status" or variant != "gated_compact"
                            or not 1 <= status_capacity <= values[0].shape[0]):
        raise ValueError("Status capacity requires a compact status route and must fit the batch")
    if variant == "gated":
        compile_inputs = tuple(values)
        function = partial(_gated_full, input_tree=input_tree, kind=kind)
    else:
        data = jax.tree.unflatten(input_tree, values)
        compile_inputs, compact_tree = jax.tree.flatten(_selected_inputs(data))
        compile_inputs = tuple(compile_inputs)
        function = partial(_gated_compact, input_tree=compact_tree, kind=kind, scalar_stats=scalar_stats,
                           status_capacity=status_capacity)
    # Only compact key and state are consumed. Context leaves remain live for finalization.
    if donate and variant != "gated_compact":
        raise ValueError("Donation requires compact operands")
    donated = tuple(range(jax.tree.structure(data[:2]).num_leaves)) if donate else ()
    lowered = jax.jit(function, donate_argnums=donated).lower(*compile_inputs)
    return lowered, route_adapter(kind, variant, input_tree), compile_inputs
