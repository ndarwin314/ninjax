"""Compiled core rollback with mixed acceptance across lanes and time."""
import jax
import jax.numpy as jnp
import numpy as np

from ninjax.battle import rollback
from ninjax.records.events import EventKind, emit, gate_events
from unit_tests.battle.test_battle import neutral_type


def _attempt(carry, inputs):
    """Write an accepted row and an independently reversible core change."""
    key, state = carry
    enabled, detail = inputs
    before = rollback.snapshot(key, state)
    candidate = gate_events(state, enabled)
    candidate = emit(candidate, EventKind.MOVE, target=0, detail=detail)
    candidate = candidate.replace(events=candidate.events.history(), turn_number=state.turn_number + 1)
    result = rollback.choose_core(enabled, (jax.random.fold_in(key, detail), candidate), before)
    return result, result[1].events.count


def _sequence(key, state, gates):
    """Scan one decision sequence with one free history slot."""
    state = state.replace(events=state.events.replace(count=state.events.data.shape[0] - jnp.int32(1)))
    return jax.lax.scan(_attempt, (key, state), (gates, jnp.arange(1, 4)))


def test_mixed_core_rollback_scan(neutral_type):
    """Reject stale writes and overflow while preserving the committed PRNG stream."""
    key, state = neutral_type
    gates = jnp.array([[False, True, False], [True, False, True], [False, False, False]])
    (keys, result), counts = jax.jit(jax.vmap(_sequence, in_axes=(None, None, 0)))(key, state, gates)
    limit = state.events.data.shape[0]
    np.testing.assert_array_equal(counts, [[limit-1, limit, limit], [limit]*3, [limit-1]*3])
    np.testing.assert_array_equal(result.events.detail[:, -1], [2, 1, 0])
    np.testing.assert_array_equal(result.events.overflow, [False, True, False])
    np.testing.assert_array_equal(result.turn_number, state.turn_number + jnp.array([1, 2, 0]))
    expected = [jax.random.fold_in(key, 2), jax.random.fold_in(jax.random.fold_in(key, 1), 3), key]
    np.testing.assert_array_equal(jax.random.key_data(keys), jnp.stack([jax.random.key_data(k) for k in expected]))
