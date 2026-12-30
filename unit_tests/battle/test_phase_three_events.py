"""Exercise diagnostic event capacities in isolated fresh interpreters."""
import os
from pathlib import Path
import subprocess
import sys

import pytest


SCRIPT = """
import jax
import jax.numpy as jnp
import numpy as np
from ninjax.records import events

capacity = int(__import__('os').environ['NINJAX_BENCH_EVENT_CAPACITY'])
size = capacity or 128
assert events.CAPACITY == size
buffer = events.EventBuffer.empty()
assert buffer.data.shape == (size, events.STORAGE_COLUMNS)

@jax.jit
def append(e, detail):
    return events._append_event(
        e, jnp.zeros((2, 1), jnp.int32), 0, 0, 0, 1, -1, detail,
        0, detail, 0, 0., True, jnp.zeros(2, jnp.int32))

for index in range(size + 1):
    buffer = append(buffer, jnp.int32(index))
jax.block_until_ready(buffer)
from unit_tests.battle.test_battle import neutral_type
_, state = neutral_type.__wrapped__()
old = events.condition_values(state).at[0].add(-1)
condition = jax.jit(events.capture_conditions_from_values)(old, state)
boost = jax.jit(events.emit_boost_changes)(state, 0, jnp.zeros(8, jnp.int32),
                                            jnp.ones(8, jnp.int32))
emitted = jax.jit(events.emit)(state, 1)
assert int(condition.events.count) == (1 if capacity else 0)
assert int(boost.events.count) == (8 if capacity else 0)
assert int(emitted.events.count) == (1 if capacity else 0)
if capacity == 0:
    assert int(buffer.count) == 0
    assert not bool(buffer.overflow)
    assert not np.any(buffer.data)
else:
    assert int(buffer.count) == size
    assert bool(buffer.overflow)
    np.testing.assert_array_equal(np.asarray(buffer.detail), np.arange(size))
    assert np.all(np.asarray(buffer.valid))
"""


@pytest.mark.parametrize("capacity", [0, 16, 24, 32, 64, 128])
def test_event_modes_jit_in_fresh_process(capacity, tmp_path):
    """Exercise ordered append, capacity overflow, and disabled recording."""
    environment = os.environ.copy()
    environment["NINJAX_BENCH_EVENT_CAPACITY"] = str(capacity)
    if capacity == 24:
        environment["NINJAX_BENCH_PACKED_EVENTS"] = "1"
    environment["JAX_PLATFORMS"] = "cpu"
    environment["JAX_ENABLE_COMPILATION_CACHE"] = "true"
    environment.setdefault("JAX_COMPILATION_CACHE_DIR", str(
        Path(__file__).resolve().parents[2] / ".profiling" / "jax-cache"))
    result = subprocess.run(
        [sys.executable, "-c", SCRIPT],
        cwd=Path(__file__).resolve().parents[2], env=environment,
        capture_output=True, text=True, timeout=90, check=False,
    )
    assert result.returncode == 0, result.stdout + result.stderr
