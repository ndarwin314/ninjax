"""Validate reuse of eager parity references and concurrent access."""
from concurrent.futures import ThreadPoolExecutor
from threading import Barrier
import time

import jax.numpy as jnp
import numpy as np
import pytest

from tools import event_rollout_common as rollout


@pytest.fixture(autouse=True)
def clear_cache():
    """Keep counters and references independent across tests."""
    rollout.clear_parity_cache()
    yield
    rollout.clear_parity_cache()


def _setup(monkeypatch):
    """Replace the expensive battle step with a deterministic scalar fixture."""
    calls = []

    class FakeBattle:
        def step(self, state, action):
            """Expose the number of eager evaluations through a shared list."""
            calls.append(1)
            time.sleep(.02)
            return state + action, state - action

    monkeypatch.setattr(rollout, 'Battle', FakeBattle)
    monkeypatch.setattr(rollout, '_source_fingerprint', lambda: b'source-a')
    return calls


def _case(state=3, action=1):
    """Build a one-lane scalar input and the expected batched output."""
    inputs = (jnp.array([state], dtype=jnp.int32), jnp.array([action], dtype=jnp.int32))
    outputs = (jnp.array([state + action]), jnp.array([state - action]), jnp.array([1]))
    return inputs, outputs


def test_reuse_still_checks_each_candidate(monkeypatch):
    """Only the CPU reference is reused and mismatched results still fail."""
    calls = _setup(monkeypatch)
    inputs, outputs = _case()
    assert rollout.check_first(inputs, outputs) == 3
    assert rollout.check_first(inputs, outputs) == 3
    with pytest.raises(AssertionError):
        rollout.check_first(inputs, (jnp.array([999]), *outputs[1:]))
    stats = rollout.parity_cache_stats()
    assert len(calls) == 1
    assert (stats['hits'], stats['misses'], stats['entries']) == (2, 1, 1)
    assert stats['bytes'] > 0 and stats['eager_seconds'] > 0


def test_input_configuration_and_source_invalidate(monkeypatch):
    """Changed input bytes, relevant settings and source each force a miss."""
    calls = _setup(monkeypatch)
    rollout.check_first(*_case())
    rollout.check_first(*_case(state=4))
    monkeypatch.setenv('NINJAX_TEST_CONFIG', 'changed')
    rollout.check_first(*_case(state=4))
    monkeypatch.setattr(rollout, '_source_fingerprint', lambda: b'source-b')
    rollout.check_first(*_case(state=4))
    assert len(calls) == rollout.parity_cache_stats()['misses'] == 4


def test_concurrent_miss_runs_once(monkeypatch):
    """Threads with identical full inputs share one serialized eager step."""
    calls = _setup(monkeypatch)
    inputs, outputs = _case()
    with ThreadPoolExecutor(max_workers=3) as pool:
        result = list(pool.map(lambda _: rollout.check_first(inputs, outputs), range(3)))
    np.testing.assert_array_equal(result, [3, 3, 3])
    assert len(calls) == 1
    assert rollout.parity_cache_stats()['hits'] == 2


def test_distinct_misses_run_concurrently(monkeypatch):
    """A different first-lane state must not serialize independent workers."""
    barrier = Barrier(2, timeout=5)

    class FakeBattle:
        def step(self, state, action):
            """Require both eager steps to reach the same point concurrently."""
            barrier.wait()
            return state + action, state - action

    monkeypatch.setattr(rollout, 'Battle', FakeBattle)
    monkeypatch.setattr(rollout, '_source_fingerprint', lambda: b'source-a')
    with ThreadPoolExecutor(max_workers=2) as pool:
        result = list(pool.map(lambda state: rollout.check_first(*_case(state=state)), [3, 4]))
    assert result == [3, 3]
    assert rollout.parity_cache_stats()['misses'] == 2


def test_cache_bound(monkeypatch):
    """A small entry limit evicts old references and forces recomputation."""
    calls = _setup(monkeypatch)
    monkeypatch.setattr(rollout, '_PARITY_CACHE_LIMIT', 1)
    rollout.check_first(*_case())
    rollout.check_first(*_case(state=4))
    rollout.check_first(*_case())
    assert len(calls) == 3
    assert rollout.parity_cache_stats()['entries'] == 1
