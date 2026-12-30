"""Focused tests for the Phase 6F continuation diagnostics."""

import jax
import jax.numpy as jnp
import numpy as np

from tools.phase_six_damage import continuation_lane_summary


def test_continuation_summary_counts_attempts_and_overflow():
    """Count each attempted continuation, including a final failed attempt."""
    first = (None, None, None, jnp.array([1, 1, 1, 0]), jnp.array([5, 3, 1, 0]))
    final = (None, None, None, jnp.array([5, 2, 1, 0]), jnp.array([5, 3, 1, 0]))
    mask = jnp.array([True, True, False, False])
    result = jax.jit(lambda a, b, c: continuation_lane_summary(a, b, c, capacity=1))(
        first, final, mask)
    assert result['initial_continuation_count'] == 2
    assert result['overflow']
    assert result['max_continuation_iterations'] == 4
    assert result['max_attempted_hits'] == 5
    assert result['max_target_hits'] == 5
    np.testing.assert_array_equal(result['live_lanes_per_iteration'],
                                  [2, 1, 1, 1, 0, 0, 0, 0, 0, 0])


def test_continuation_summary_handles_empty_selection():
    """An empty continuation reports zero work and no overflow."""
    carry = (None, None, None, jnp.array([1, 1]), jnp.array([1, 5]))
    result = continuation_lane_summary(carry, carry, jnp.array([False, False]), capacity=0)
    assert result['initial_continuation_count'] == 0
    assert not result['overflow']
    assert result['max_target_hits'] == 0
    np.testing.assert_array_equal(result['live_lanes_per_iteration'], np.zeros(10))
