"""Batch-wide forced-switch gate for the compact hit-finalization stage.

The input and output retain the compact finalizer's flat ABI. The split
follows the existing routing tail around the single forced-switch call.
"""
from functools import partial

import jax
from jax import lax
import jax.numpy as jnp

from ninjax.moves import routing
from tools import benchmark_staged_step as staged
from tools import staged_compact_candidates as compact


_pre_switch = staged.stage_of(
    routing._move_hits,
    "pre_forced_switch",
    "key, state, attacker_index, move, branch, ident",
    "target = 1 - attacker_index",
    "key, state = force_switch_target",
    "    return key, state, damaging, drag_hit\n",
)

_post_switch = staged.stage_of(
    routing._move_hits,
    "post_forced_switch",
    "key, state, attacker_index, move, branch, parting, ident",
    "bench = ",
)


def _skip_pre_switch(key, state, attacker_index, move, branch, ident):
    """Keep the lane and supply false forced-switch metadata."""
    return key, state, jnp.bool_(False), jnp.bool_(False)


def _prepare_lane(route, key, state):
    """Run the existing hit branches and the portion before forced switching."""
    _, _, _, player, _, _, delayed, effects, ready, hit = route
    move, branch, stat, boost, forced, _ = hit
    run_hit = effects & ~delayed & ready
    other = jnp.where(run_hit & (branch >= 2), branch - 1, 0)
    key, state = lax.switch(
        other,
        (routing._skip_hit_effects, routing.do_stat_boost_from_move,
         routing.do_flash_fire_from_move, routing.do_healing_from_move,
         routing.is_immune, routing._skip_hit_effects),
        key, state, player, move, stat, boost,
    )
    key, state, damaging, drag_hit = lax.cond(
        run_hit, _pre_switch, _skip_pre_switch,
        key, state, player, move, branch, move.identifier[0],
    )
    return key, state, damaging, run_hit & (forced | drag_hit)


def _execute_lane(key, state, player, move, damaging, selected):
    """Run forced-switch preparation and commitment on a selected lane."""
    return routing.force_switch_target(
        key, state, player, wind=move.identifier[0] == 18,
        enabled=selected, damaging=damaging,
        target_ability=routing.ability_against_move(state, 1 - player, move)[0],
        ignore_entry_ability=move.ignore_ability[0],
    )


def _execute_batch(data):
    """Execute original forced-switch handling when at least one lane needs it."""
    key, state, player, move, damaging, selected = data
    return jax.vmap(_execute_lane)(key, state, player, move, damaging, selected)


def _keep_batch(data):
    """Retain the batch key and state when no lane needs forced switching."""
    return data[0], data[1]


def _finish_lane(route, key, state):
    """Run pivot bookkeeping and the original staged rollback sequence."""
    before_effects, before_accuracy, before_hit, player, immediate, event_context, delayed, effects, ready, hit = route
    move, branch, _, _, _, parting = hit
    run_hit = effects & ~delayed & ready
    key, state = lax.cond(
        run_hit, _post_switch, staged._keep_args,
        key, state, player, move, branch, parting, move.identifier[0],
    )
    key, state = staged._choose_pair(ready, (key, state), before_hit)
    state = lax.cond(
        effects & ~delayed, routing.release_fling_item, staged._keep_state,
        state, player, immediate.flung_item[0],
    )
    key, state = staged._choose_pair(~delayed, (key, state), before_accuracy)
    state = state.replace(event_context=event_context)
    return staged._choose_pair(effects, (key, state), before_effects)


def _finish_batch(route, key, state):
    """Finalize a batch and gate the forced-switch block outside vmap."""
    key, state, damaging, selected = jax.vmap(_prepare_lane)(route, key, state)
    player = route[3]
    move = route[-1][0]
    key, state = lax.cond(
        jnp.any(selected), _execute_batch, _keep_batch,
        (key, state, player, move, damaging, selected),
    )
    return jax.vmap(_finish_lane)(route, key, state)


def _flat_candidate(*values, input_tree):
    """Execute the gated hit finalizer with its compact flat boundary."""
    return tuple(jax.tree.leaves(_finish_batch(*jax.tree.unflatten(input_tree, values))))


def _fused_candidate(*values, input_tree):
    """Apply the gated hit finalizer and commit each move in one executable."""
    (move_context, route), key, state = jax.tree.unflatten(input_tree, values)
    key, state = _finish_batch(route, key, state)
    result = jax.vmap(staged.finalize_move)((move_context, key, state))
    return tuple(jax.tree.leaves(result))


def lower_fused_finalizers(values, tree):
    """Lower the fused stage from the hit inputs to the move finalizer outputs."""
    return jax.jit(partial(_fused_candidate, input_tree=tree)).lower(*values)


def _full_candidate(*values, input_tree, compact_tree):
    """Use the same gate without changing the original full stage boundary."""
    (move_context, route), key, state = jax.tree.unflatten(input_tree, values)
    selected = jax.tree.leaves((route, key, state))
    result = _flat_candidate(*selected, input_tree=compact_tree)
    return *jax.tree.leaves(move_context), *result


def _execute_full(executable, *values):
    """Keep the original full hit-finalization calling convention."""
    return executable(*values)


def candidate_adapter(name, tree):
    """Return the compact finalizer adapter for a reloaded executable."""
    if name == "finalize_hit_full":
        return _execute_full
    if name != "finalize_hit":
        raise ValueError("name must be finalize_hit")
    return compact.candidate_adapter(name, tree)


def lower_candidate(name, values, tree):
    """Lower the gated compact finalizer using the existing flat stage ABI."""
    adapter = candidate_adapter(name, tree)
    indices, _ = compact._layout("finalize_hit", tree)
    context, key, state = jax.tree.unflatten(tree, values)
    _, compact_tree = jax.tree.flatten((context[1], key, state))
    inputs = tuple(values[index] for index in indices)
    if name == "finalize_hit_full":
        lowered = jax.jit(partial(_full_candidate, input_tree=tree, compact_tree=compact_tree)).lower(*values)
    else:
        lowered = jax.jit(partial(_flat_candidate, input_tree=compact_tree)).lower(*inputs)
    return lowered, adapter
