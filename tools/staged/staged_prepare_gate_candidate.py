"""Batch-wide queue and replacement gates for the staged prepare stage."""

from functools import partial

import jax
from jax import lax
import jax.numpy as jnp

from ninjax.battle import scheduler
from ninjax.battle.types import Phase
from ninjax.records.events import EventBuffer


def prepare_eligible(data):
    """Return per-lane queue and replacement predicates for a staged batch."""
    state, _, _, accepted = data
    turn = state.phase == Phase.TURN
    return accepted & turn, accepted & ~turn


def _clear_events(state, accepted):
    """Clear previous transition events only for accepted decisions."""
    events = state.event_history
    if events.announcements is None:
        events = events.with_move_announcements()
    empty = EventBuffer.empty()
    events = jax.tree.map(partial(jnp.where, accepted), empty, events)
    return state.with_transition_events(events)


def _keep_state(state, actions):
    """Preserve a lane that does not select the callback."""
    return state


def _queue_lane(state, actions, selected):
    """Queue one accepted ordinary turn without changing other lanes."""
    return lax.cond(selected, scheduler._queue_actions, _keep_state, state, actions)


def _replacement_lane(state, actions, selected):
    """Run one accepted replacement or revival without changing other lanes."""
    return lax.cond(selected, scheduler.replace_active, _keep_state, state, actions)


def _queue_batch(data):
    """Queue each selected ordinary turn in a batch."""
    state, actions, selected = data
    return jax.vmap(_queue_lane)(state, actions, selected)


def _replacement_batch(data):
    """Resolve selected replacement and revival lanes in a batch."""
    state, actions, selected = data
    return jax.vmap(_replacement_lane)(state, actions, selected)


def _skip_batch(data):
    """Keep the batched state when no lane selects this callback."""
    return data[0]


def _accepted_tail(state):
    """Record whether field work remains and enter the turn phase."""
    finished_replacement = ~state.field_pending
    return state.replace(phase=jnp.int32(Phase.TURN)), finished_replacement


def _rejected_tail(state):
    """Keep a rejected decision and its original event buffer."""
    return state, jnp.bool_(False)


def _finish_lane(state, accepted):
    """Apply the accepted-only phase and replacement bookkeeping."""
    return lax.cond(accepted, _accepted_tail, _rejected_tail, state)


def _prepare_batch(data):
    """Gate queue construction and replacement separately for a full batch."""
    state, actions, valid, accepted = data
    state = state.separate_history()
    queue, replacement = prepare_eligible(data)

    # Clear event buffers before either callback, preserving rejected lanes.
    state = jax.vmap(_clear_events)(state, accepted)
    state = lax.cond(jnp.any(queue), _queue_batch, _skip_batch,
                     (state, actions, queue))
    state = lax.cond(jnp.any(replacement), _replacement_batch, _skip_batch,
                     (state, actions, replacement))
    state, finished_replacement = jax.vmap(_finish_lane)(state, accepted)
    return state, finished_replacement, valid, accepted


def _flat_candidate(*values, tree):
    """Run the gated batch with the original flattened prepare interface."""
    data = jax.tree.unflatten(tree, values)
    return tuple(jax.tree.leaves(_prepare_batch(data)))


def _execute_flat(executable, *values):
    """Forward the original flattened stage operands to an executable."""
    return executable(*values)


def candidate_adapter(name, tree):
    """Provide the original prepare-stage adapter for a saved executable."""
    if name != "prepare":
        raise ValueError("name must be prepare")
    return _execute_flat


def lower_candidate(name, values, tree):
    """Lower the batch-gated prepare stage on the exact saved input tree."""
    adapter = candidate_adapter(name, tree)
    function = partial(_flat_candidate, tree=tree)
    return jax.jit(function).lower(*values), adapter
