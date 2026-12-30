"""Compare packed event output with the original public event representation."""
import os
from pathlib import Path
import subprocess
import sys
import pytest



SCRIPT = r"""
import json
import jax
import jax.numpy as jnp
import numpy as np
from ninjax.records import events
from ninjax.observations import observe
from ninjax.battle.environment import Battle
from unit_tests.battle.test_battle import neutral_type

def append(buffer, index):
    return events._append_event(
        buffer, jnp.array([[0], [1]]), -1, 0, 999, events.EventKind.HP,
        jnp.where(index % 2, 1, -1), index * 1000, -90000, 90000,
        -12345, -0.25, index != 3, jnp.array([-1, 4]), 5)

def sequence(seed):
    initial = events.EventBuffer.empty()
    def step(buffer, index):
        return append(buffer, index + seed), ()
    result, _ = jax.lax.scan(step, initial, jnp.arange(130))
    return result.unpack(), result.apparent_slot, result.apparent_switch_to

assert events.EventBuffer.empty().data.shape == (events.CAPACITY, 6 if events.PACKED_EVENTS else 11)
outputs = jax.jit(jax.vmap(sequence))(jnp.array([0, 1]))
_, state = neutral_type.__wrapped__()
before = events.condition_values(state) + 1
state = jax.jit(events.capture_conditions_from_values)(before, state)
state = jax.jit(events.emit_boost_changes)(
    state, 0, jnp.zeros(8, jnp.int32), jnp.arange(8, dtype=jnp.int32))
state = jax.jit(events.emit)(state, events.EventKind.MOVE, target=-1, detail=999)
# Public player observations use distinct hidden-information projections.
episode, _ = Battle(state.team).reset(jax.random.key(19))
episode = episode.replace(battle=episode.battle.replace(events=state.events))
views = jax.jit(observe, static_argnums=0)(Battle(), episode).transitions
result = (outputs, state.events.unpack(), state.events.apparent_slot,
          state.events.apparent_switch_to, views)
jax.block_until_ready(result)
print(json.dumps([np.asarray(x).tolist() for x in jax.tree.leaves(result)]))
"""


def execute_mode(packed, capacity):
    """Run one representation in a fresh interpreter with JIT enabled."""
    environment = os.environ.copy()
    environment.update(NINJAX_BENCH_PACKED_EVENTS=str(packed),
                       NINJAX_BENCH_EVENT_CAPACITY=str(capacity),
                       JAX_PLATFORMS="cpu",
                       JAX_ENABLE_COMPILATION_CACHE="false")
    result = subprocess.run(
        [sys.executable, "-c", SCRIPT],
        cwd=Path(__file__).resolve().parents[2], env=environment,
        capture_output=True, text=True, timeout=180, check=False)
    assert result.returncode == 0, result.stdout + result.stderr
    return result.stdout


@pytest.mark.parametrize("capacity", [16, 32, 40, 48, 64, 128])
def test_packed_events_equal_original_in_fresh_processes(capacity):
    """Preserve ordered events, sentinel values, overflow and both player views."""
    assert execute_mode(1, capacity) == execute_mode(0, capacity)
