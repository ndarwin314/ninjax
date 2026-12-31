"""Speculative move rollback with one live, write-gated event history."""
from functools import partial

import jax
from jax import lax
import jax.numpy as jnp

from ninjax.moves import routing
from ninjax.records.pending import commit_pending, empty_pending


def snapshot(key, state):
    """Save the PRNG key and battle core without retaining event arrays."""
    return key, state.core()


def choose_core(enabled, updated, old):
    """Select one lane's key and core while preserving its accepted writes.

    The caller must gate speculative writes before entering the region.
    An outer rollback cannot undo events once appended to the live writer.
    """
    key, state = updated
    selected, core = jax.tree.map(partial(jnp.where, enabled),
                                  snapshot(key, state), snapshot(*old))
    writer = getattr(state, 'events', None)
    return selected, core if writer is None else core.with_writer(writer)


def _keep_state(state, *_):
    """Skip item release for delayed or unexecuted effects."""
    return state


def finalize_hit(key, state, before_effects, before_accuracy, before_hit,
                 player, immediate, event_context, delayed, effects, ready):
    """Reuse one history while undoing only speculative core and key changes."""
    key, state = choose_core(ready, (key, state), before_hit)
    # Capture the one possible item row outside the history-sized branch.
    history = state.events
    state = state.replace(events=empty_pending(1))
    state = lax.cond(effects & ~delayed, routing.release_fling_item, _keep_state,
                     state, player, immediate.flung_item[0])
    state = state.replace(events=commit_pending(history, state.events))
    key, state = choose_core(~delayed, (key, state), before_accuracy)
    state = state.replace(event_context=event_context)
    return choose_core(effects, (key, state), before_effects)
