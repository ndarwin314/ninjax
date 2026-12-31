"""Keep accumulated transition rows outside staged damage and status work."""
from functools import partial
import os

import jax
from jax import lax
import jax.numpy as jnp

from ninjax.records.events import EventKind, GatedEvents, RECORD_EVENTS
from ninjax.records.pending import commit_pending, empty_pending


ENABLED = RECORD_EVENTS and os.environ.get('NINJAX_BENCH_PENDING_ROUTES') == '1'
_CAPACITY = 16


def _select_lane(candidate, replayed, *, replay):
    """Select replayed leaves without bringing accumulated events into the select."""
    shape = replay.shape + (1,) * (candidate.ndim - replay.ndim)
    return jnp.where(replay.reshape(shape), replayed, candidate)


def _replay_failed(operands, *, execute):
    """Retry failed lanes from their original inputs and retain their live writer."""
    data, enabled, candidate = operands
    key, state = execute(data, enabled)
    candidate_key, candidate_state = candidate
    selected_key, core = jax.tree.map(
        partial(_select_lane, replay=enabled),
        (candidate_key, candidate_state.core()), (key, state.core()))
    return selected_key, core, state.events


def _keep_candidate(operands):
    """Return completed core and the untouched destination history."""
    data, _, (key, state) = operands
    return key, state.core(), data[1].events


def run_pending_route(data, enabled, *, execute):
    """Run a batched append-only route and commit its accepted rows by lane.

    The callback must preserve key and state on disabled lanes. The original
    key and history remain available for a local overflow or a switch write.
    Neither case commits any rows from the failed attempt.
    """
    return lax.cond(jnp.any(enabled), partial(_run_pending_route, execute=execute),
                    _skip_pending_route, data, enabled)


def _skip_pending_route(data, enabled):
    """Keep the original route output when no lane is selected."""
    return data[:2]


def _run_pending_route(data, enabled, *, execute):
    """Collect local rows, replay if necessary, then append the accepted prefix."""
    key, state, *operands = data
    battle, history = state.split()
    capacity = min(_CAPACITY, history.data.shape[1])
    local = jax.tree.map(lambda leaf: jnp.broadcast_to(leaf, (enabled.size, *leaf.shape)),
                         empty_pending(capacity))
    candidate = execute((key, battle.with_writer(local), *operands), enabled)
    pending = candidate[1].events
    remaining = history.data.shape[1] - history.count
    storable = jnp.arange(capacity) < jnp.minimum(pending.count, remaining)[:, None]
    has_switch = jnp.any(storable & (pending.kind == EventKind.SWITCH), axis=1)
    accepted = enabled
    if isinstance(history, GatedEvents):
        accepted = accepted & history.enabled
    # If the destination already fits within the local prefix, later rows
    # only affect sticky overflow. Replaying them could not change storage.
    replay = accepted & ((pending.overflow & (remaining > capacity)) | has_switch)
    key, core, destination = lax.cond(
        jnp.any(replay), partial(_replay_failed, execute=execute), _keep_candidate,
        (data, replay, candidate))
    commit = accepted & ~replay
    rows = pending.replace(count=jnp.where(commit, pending.count, 0),
                           overflow=commit & pending.overflow)
    return key, core.with_writer(jax.vmap(commit_pending)(destination, rows))
