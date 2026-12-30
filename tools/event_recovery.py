"""Replay overflowing event-study lanes with a larger event buffer."""
import os
from pathlib import Path
import pickle
import subprocess
import sys
import tempfile

import jax
import jax.numpy as jnp
import numpy as np

from ninjax.battle.environment import Battle
from ninjax.records.events import CAPACITY, PACKED_EVENTS, resize_move_announcements


def _resize_events(events, capacity):
    """Resize event rows while preserving scalar count and overflow fields."""
    rows = ('data', 'hp_fraction_change', 'apparent_slot', 'apparent_switch_to')
    updates = {}
    for name in rows:
        value = np.asarray(getattr(events, name))
        size = value.shape[0]
        if size < capacity:
            value = np.pad(value, [(0, capacity - size)] + [(0, 0)] * (value.ndim - 1))
        updates[name] = value[:capacity]
    summary = resize_move_announcements(getattr(events, 'announcements', None), capacity)
    return events.replace(**updates, announcements=summary, count=np.minimum(events.count, capacity),
                          overflow=np.asarray(events.overflow) | (events.count > capacity))


def _prefix(state, timestep):
    """Project full events onto the primary buffer, retaining overflow markers."""
    state = state.with_transition_events(_resize_events(state.event_history, CAPACITY))
    transitions = timestep.observation.transitions
    fields = {}
    for name in transitions.__dataclass_fields__:
        value = getattr(transitions, name)
        if name not in ('count', 'overflow'):
            fields[name] = np.asarray(value)[:, :CAPACITY]
    fields['overflow'] = np.asarray(transitions.overflow) | (np.asarray(transitions.count) > CAPACITY)
    fields['count'] = np.minimum(transitions.count, CAPACITY)
    timestep = timestep.replace(observation=timestep.observation.replace(
        transitions=transitions.replace(**fields)))
    return state, timestep


def _worker(input_path, output_path):
    """Run complete scalar public steps in a fresh CPU interpreter."""
    with open(input_path, 'rb') as stream:
        inputs = pickle.load(stream)
    results = []
    with jax.disable_jit():
        for state, action in inputs:
            state = state.with_transition_events(_resize_events(state.event_history, 128))
            state, action = jax.device_put((state, action), jax.devices("cpu")[0])
            state, action = jax.tree.map(jnp.asarray, (state, action))
            result = Battle().step(state, action)
            if bool(result[0].event_history.overflow):
                raise RuntimeError('128-slot fallback overflowed')
            if bool(result[1].extras['invalid_action']):
                raise RuntimeError('Fallback rejected an action accepted by the primary step')
            results.append(jax.device_get(result))
    with open(output_path, 'wb') as stream:
        pickle.dump(results, stream, protocol=5)


@jax.jit
def _merge(original, values, positions):
    """Scatter all output leaves through one compiled operation."""
    return jax.tree.map(lambda batch, value: batch.at[positions].set(value), original, values)


def recover(state, action, after, timestep, indices, sidecar_path):
    """Replace overflow lanes using original inputs and retain their full events.

    The returned primary-capacity projections mark overflow. The sidecar pickle contains
    authoritative complete 128-row state and observation events.
    """
    if CAPACITY not in (24, 32) or not PACKED_EVENTS:
        raise ValueError('Recovery requires packed 24- or 32-slot primary events')
    indices = np.asarray(indices, dtype=np.int64)
    if indices.ndim != 1 or len(np.unique(indices)) != len(indices):
        raise ValueError('Overflow indices must be a unique one-dimensional list')
    if not len(indices):
        return after, timestep, np.empty(0, np.int32)
    size = state.phase.shape[0]
    if np.any((indices < 0) | (indices >= size)):
        raise ValueError('Overflow index outside batch')
    inputs = [jax.device_get(jax.tree.map(lambda x: x[int(i)], (state, action))) for i in indices]
    env = os.environ.copy()
    env.update(NINJAX_BENCH_EVENT_CAPACITY='128', NINJAX_BENCH_PACKED_EVENTS='1',
               JAX_PLATFORMS='cpu')
    with tempfile.TemporaryDirectory(prefix='ninjax-event-replay-') as temp:
        inp, out = Path(temp) / 'input.pkl', Path(temp) / 'output.pkl'
        with inp.open('wb') as stream:
            pickle.dump(inputs, stream, protocol=5)
        subprocess.run([sys.executable, '-m', 'tools.event_recovery', str(inp), str(out)],
                       env=env, check=True)
        with out.open('rb') as stream:
            results = pickle.load(stream)
    if len(results) != len(indices):
        raise RuntimeError('Fallback returned an unexpected number of lanes')
    sidecar_path = Path(sidecar_path)
    with sidecar_path.open('xb') as stream:
        pickle.dump({'indices': indices, 'results': results}, stream, protocol=5)
    projected = [_prefix(*result) for result in results]
    replacement = jax.tree.map(lambda *xs: jnp.stack([jnp.asarray(x) for x in xs]), *projected)


    after, timestep = _merge((after, timestep), replacement, jnp.asarray(indices))
    counts = np.asarray([int(result[0].event_history.count) for result in results], np.int32)
    return after, timestep, counts



if __name__ == '__main__':
    _worker(sys.argv[1], sys.argv[2])
