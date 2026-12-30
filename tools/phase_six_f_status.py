"""Research-only status stage variants for the Phase 6F measurements.

The original flattened stage boundary and all lane ordering are preserved.
Each variant is compiled separately and never modifies the battle engine's
default status path. Diagnostic reductions are intended for untimed passes.
"""
from functools import partial
from types import FunctionType

import jax
from jax import lax
import jax.numpy as jnp

from ninjax.moves import routing, status
from ninjax.side import stat_effects
from tools.staged import staged_route_experiments as routes


def _narrow_scan_step(state, change, *, player, opposing, ability, source):
    """Keep only state in the explicit scan carry, with ordered callbacks."""
    state = stat_effects.stages(state, player, change[0], change[1], opposing,
                                target_ability=ability, source=source)
    return state, None


def narrow_stat_changes(state, player, indices, amounts, opposing=False, *,
                        target_ability=None, source=None):
    """Apply all padded stage changes while retaining invariant operands outside the carry."""
    indices = jnp.asarray(indices, jnp.int32)
    amounts = jnp.asarray(amounts, jnp.int32)
    ability = state.ability[player, 0] if target_ability is None else target_ability
    source = state.event_context.source if source is None else jnp.asarray(source, jnp.int32)
    step = partial(_narrow_scan_step, player=player, opposing=opposing,
                   ability=ability, source=source)
    return lax.scan(step, state, (indices, amounts))[0]


def pending_substitute(state, player):
    """Append the condition once after the HP payment branch, in original order."""
    cost, eligible = status._substitute_terms(state, player)
    install = partial(status._install_substitute, player=player, cost=cost)
    state = lax.cond(eligible, install, status._identity, state)
    return status.emit(state, status.EventKind.CONDITION, player, detail=13,
                       before=0, after=1, enabled=eligible)


def _status_variant(**overrides):
    """Clone status-local call sites into a private namespace for this experiment."""
    namespace = dict(vars(status))
    for name, function in vars(status).items():
        if isinstance(function, FunctionType) and function.__module__ == status.__name__:
            clone = FunctionType(function.__code__, namespace, function.__name__,
                                 function.__defaults__, function.__closure__)
            clone.__kwdefaults__ = function.__kwdefaults__
            namespace[name] = clone
    namespace.update(overrides)
    return namespace['_status_move_effects']


_CALLBACKS = {
    'narrow_stat': _status_variant(stat_changes=narrow_stat_changes),
    'pending_event': _status_variant(create_substitute=pending_substitute),
}


def _variant_lane(key, state, player, move, stat, boost, selected, *, callback):
    """Run the status callback using the selected variant on selected lanes."""
    return lax.cond(selected, callback, routing._skip_hit_effects,
                    key, state, player, move, stat, boost)


def _run_variant(data, *, callback):
    """Run a candidate callback over a batch with the original route mask."""
    key, state, player, move, stat, boost, delayed, effects, ready, branch, forced = data
    selected = routes._eligible('status', delayed, effects, ready, branch, forced)
    return jax.vmap(partial(_variant_lane, callback=callback))(key, state, player, move, stat, boost, selected)


def flat_status(*values, tree, variant, capacity=1024):
    """Return only flattened updated key and state for the status stage."""
    data = jax.tree.unflatten(tree, values)
    compact = routes._selected_inputs(data)
    _, _, _, _, _, _, delayed, effects, ready, branch, forced = compact
    selected = routes._eligible('status', delayed, effects, ready, branch, forced)
    if variant in _CALLBACKS:
        function = partial(_run_variant, callback=_CALLBACKS[variant])
    elif variant == 'compact_lanes':
        width = compact[0].shape[0]
        if capacity < 1 or capacity > width:
            raise ValueError('capacity must be between one and the batch width')
        function = partial(routes.compact_status, capacity=capacity)
    else:
        raise ValueError(f'Unknown status variant {variant}')
    output = lax.cond(jnp.any(selected), function, routes._skip_compact, compact)
    return tuple(jax.tree.leaves(output))


def flat_diagnostics(*values, tree):
    """Count eligible lanes, selected handler mix and nonzero stat entries."""
    data = jax.tree.unflatten(tree, values)
    _, _, _, move, _, _, delayed, effects, ready, branch, forced = routes._selected_inputs(data)
    selected = routes._eligible('status', delayed, effects, ready, branch, forced)
    handler = jax.vmap(status.status_handler_index)(move)
    return {
        'eligible': jnp.sum(selected, dtype=jnp.int32),
        'handler_counts': jnp.bincount(jnp.where(selected, handler, 16), length=17)[:16],
        'nonzero_stat_entries': jnp.sum((move.boost_stages != 0) & selected[:, None], dtype=jnp.int32),
        'lanes_with_stat_entries': jnp.sum(jnp.any(move.boost_stages != 0, axis=-1) & selected,
                                           dtype=jnp.int32),
    }
