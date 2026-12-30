"""Shared keyed resets, policy selection, parity and event accounting."""
from collections import OrderedDict
from concurrent.futures import Future
import hashlib
import os
from pathlib import Path
from threading import RLock
from time import perf_counter

import jax
import jax.numpy as jnp
import numpy as np

from ninjax.battle.environment import Battle
from ninjax.records.events import CAPACITY, PACKED_EVENTS, RECORD_EVENTS
from tools import benchmark_staged_step as bench
from tools.event_policies import choose_actions
from tools.event_study import POLICIES, SCHEDULE


SCHEDULE_IDS = np.array([POLICIES.index(name) for name in SCHEDULE], np.int32)
CAPS = (16, 24, 32, 40, 48, 64)

_PARITY_CACHE_LOCK = RLock()
_PARITY_CACHE = OrderedDict()
_PARITY_INFLIGHT = {}
_PARITY_CACHE_LIMIT = 16
_PARITY_CACHE_BYTES = 64 * 1024 * 1024
_PARITY_STATS = dict(hits=0, misses=0, key_seconds=0.0, eager_seconds=0.0, wait_seconds=0.0,
                     comparison_seconds=0.0)
_SOURCE_STATE = None


def _source_fingerprint():
    """Fingerprint battle and parity sources, refreshing if any file changes."""
    global _SOURCE_STATE
    root = Path(__file__).resolve().parents[1]
    paths = sorted(p for p in (root / 'ninjax').rglob('*')
                   if p.is_file() and '__pycache__' not in p.parts and p.suffix != '.pyc') + [
        root / 'tools/event_rollout_common.py', root / 'tools/benchmark_staged_step.py']
    stamp = tuple((str(p.relative_to(root)), p.stat().st_mtime_ns, p.stat().st_size) for p in paths)
    if _SOURCE_STATE is None or _SOURCE_STATE[0] != stamp:
        digest = hashlib.sha256()
        for path in paths:
            digest.update(str(path.relative_to(root)).encode())
            digest.update(b'\0')
            digest.update(path.read_bytes())
        _SOURCE_STATE = (stamp, digest.digest())
    return _SOURCE_STATE[1]


def _reference_identity(inputs):
    """Capture the complete scalar input, static tree, configuration and source."""
    leaves, tree = jax.tree.flatten(inputs)
    frozen = []
    for leaf in leaves:
        dtype = leaf.dtype
        typed_key = jax.dtypes.issubdtype(dtype, jax.dtypes.prng_key)
        value = jax.random.key_data(leaf) if typed_key else leaf
        array = np.asarray(jax.device_get(value))
        frozen.append((str(dtype), tuple(array.shape), bool(getattr(leaf, 'weak_type', False)),
                       str(jax.random.key_impl(leaf)) if typed_key else None, array.tobytes()))
    config = tuple(sorted((name, value) for name, value in os.environ.items()
                          if name.startswith(('NINJAX_', 'JAX_', 'XLA_'))))
    jax_config = tuple(sorted((name, repr(value)) for name, value in jax.config.values.items()))
    return (tree, tuple(frozen), config, jax_config, CAPACITY, PACKED_EVENTS,
            RECORD_EVENTS, _source_fingerprint())


def clear_parity_cache():
    """Discard expected references and reset the process-local counters."""
    with _PARITY_CACHE_LOCK:
        _PARITY_CACHE.clear()
        for name in _PARITY_STATS:
            _PARITY_STATS[name] = 0 if name in ('hits', 'misses') else 0.0


def parity_cache_stats():
    """Report cache hits, misses, retained bytes and accumulated timings."""
    with _PARITY_CACHE_LOCK:
        return {**_PARITY_STATS, 'entries': len(_PARITY_CACHE),
                'bytes': sum(item[2] for item in _PARITY_CACHE.values())}


def reset_one(team, key):
    """Start a battle and retain only the two masks needed by the policy."""
    # Jumanji builds concrete specs outside the trace. Only teams vary by lane.
    with jax.ensure_compile_time_eval():
        env = Battle()
    env.teams = team
    state, timestep = env.reset(key)
    return state, timestep.extras['legal_action_mask'], timestep.extras['tera_action_mask']


@jax.jit
def initialize(teams, ids, seed):
    """Key each battle independently of batch width and padding."""
    keys = jax.vmap(jax.random.fold_in, in_axes=(None, 0))(jax.random.key(seed), ids)
    return jax.vmap(reset_one)(teams, keys)


@jax.jit
def select(state, legal, tera, ids, policies, seed, step):
    """Use a separate policy stream indexed by game and decision number."""
    base = jax.random.fold_in(jax.random.key(seed), 0xffffffff)
    steps = jnp.broadcast_to(step, ids.shape)
    step_keys = jax.vmap(jax.random.fold_in, in_axes=(None, 0))(base, steps)
    keys = jax.vmap(jax.random.fold_in)(step_keys, ids)
    return choose_actions(keys, policies, state, legal, tera)


def lane(tree, index):
    """Copy a single lane for scalar parity without moving the whole batch."""
    return jax.tree.map(lambda value: value[index], tree)


def check_first(inputs, outputs):
    """Compare every candidate output leaf to the cached eager CPU reference.

    Entries are keyed by the complete first-lane input and runtime identity.
    Concurrent misses for the same key share one eager evaluation.
    """
    cpu = jax.devices('cpu')[0]
    started = perf_counter()
    with jax.default_device(cpu), jax.disable_jit():
        state, action = jax.device_put(lane(inputs, 0), cpu)
    with _PARITY_CACHE_LOCK:
        identity = _reference_identity((state, action))
        _PARITY_STATS['key_seconds'] += perf_counter() - started
        if identity in _PARITY_CACHE:
            _PARITY_STATS['hits'] += 1
            expected, _, _ = _PARITY_CACHE[identity]
            _PARITY_CACHE.move_to_end(identity)
            pending = None
            owner = False
        elif identity in _PARITY_INFLIGHT:
            _PARITY_STATS['hits'] += 1
            pending = _PARITY_INFLIGHT[identity]
            owner = False
        else:
            _PARITY_STATS['misses'] += 1
            pending = _PARITY_INFLIGHT[identity] = Future()
            owner = True
    if owner:
        try:
            started = perf_counter()
            with jax.default_device(cpu), jax.disable_jit():
                after, timestep = Battle().step(state, action)
                expected = bench.to_host(jax.tree.map(jnp.asarray, (after, timestep, jnp.int32(1))))
            size = _reference_bytes(identity, expected)
            with _PARITY_CACHE_LOCK:
                _PARITY_STATS['eager_seconds'] += perf_counter() - started
                if size <= _PARITY_CACHE_BYTES:
                    while _PARITY_CACHE and (len(_PARITY_CACHE) >= _PARITY_CACHE_LIMIT or
                            sum(item[2] for item in _PARITY_CACHE.values()) + size > _PARITY_CACHE_BYTES):
                        _PARITY_CACHE.popitem(last=False)
                    _PARITY_CACHE[identity] = (expected, identity, size)
                pending.set_result(expected)
                del _PARITY_INFLIGHT[identity]
        except BaseException as error:
            with _PARITY_CACHE_LOCK:
                pending.set_exception(error)
                del _PARITY_INFLIGHT[identity]
            raise
    elif pending is not None:
        started = perf_counter()
        try:
            expected = pending.result()
        finally:
            with _PARITY_CACHE_LOCK:
                _PARITY_STATS['wait_seconds'] += perf_counter() - started
    started = perf_counter()
    try:
        return bench.check_reference(lane(outputs, 0), expected)
    finally:
        with _PARITY_CACHE_LOCK:
            _PARITY_STATS['comparison_seconds'] += perf_counter() - started


def _reference_bytes(identity, expected):
    """Bound retained array data in both the cache key and expected output."""
    return (sum(len(item[-1]) for item in identity[1]) +
            sum(np.asarray(value).nbytes for value in jax.tree.leaves(expected)))


def record(counts, batches, policy_ids, occupied, active):
    """Count only accepted decisions and retain simultaneous exceedances."""
    used = occupied[active]
    for index, name in enumerate(POLICIES):
        values = occupied[active & (policy_ids == index)]
        counts[name].update(map(int, values))
    batches.append([len(used), *(int((used > cap).sum()) for cap in CAPS)])
