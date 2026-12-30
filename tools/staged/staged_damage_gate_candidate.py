"""Empty damage-route gate that preserves the existing secondary mask."""
from functools import partial

import jax
from jax import lax
import jax.numpy as jnp

from tools.staged import staged_route_experiments as routes
from tools.staged import staged_secondary_candidates as secondary


def _run_damage(values, *, input_tree):
    """Use the previous compact secondary-masked callback."""
    return secondary._compact_secondary_damage(*values, input_tree=input_tree)


def _skip_damage(values, *, input_tree):
    """Keep the unchanged stage key and state."""
    key, state, *_ = jax.tree.unflatten(input_tree, values)
    return tuple(jax.tree.leaves((key, state)))


def _flat_damage(*values, input_tree):
    """Gate the previously deployed damage executable path."""
    _, _, _, _, _, _, delayed, effects, ready, branch, forced = jax.tree.unflatten(input_tree, values)
    selected = routes._eligible("damage", delayed, effects, ready, branch, forced)
    return lax.cond(jnp.any(selected),
                    partial(_run_damage, input_tree=input_tree),
                    partial(_skip_damage, input_tree=input_tree), values)


def candidate_adapter(name, tree):
    """Keep the previous compact damage stage's public ABI."""
    return routes.route_adapter(name, "gated_compact", tree)


def lower_candidate(name, values, tree):
    """Lower the gate without changing the existing secondary mask."""
    if name != "damage":
        raise ValueError(name)
    data = jax.tree.unflatten(tree, values)
    _, compact_tree = jax.tree.flatten(routes._selected_inputs(data))
    indices, _ = routes._compact_flat_layout(tree)
    operands = tuple(values[index] for index in indices)
    lowered = jax.jit(partial(_flat_damage, input_tree=compact_tree)).lower(*operands)
    return lowered, candidate_adapter(name, tree)
