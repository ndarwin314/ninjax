"""Compiled batched condition events preserve lane state and event order."""
import jax
import jax.numpy as jnp
import numpy as np
import pytest

from ninjax.records.events import CAPACITY, capture_conditions_from_values, condition_values
from unit_tests.battle.test_battle import neutral_type
from unit_tests.battle.test_condition_events import _sequential_events


@pytest.mark.jit
def test_condition_events_vmap_and_scan(neutral_type):
    """Mixed lanes and successive appends match independent sequential rows."""
    _, state = neutral_type
    state = state.replace(active_index=jnp.array([[2], [4]], jnp.int32),
                          illusion_slot=jnp.array([5, -1], jnp.int32))
    variants = [state.replace(events=state.events.replace(count=jnp.int32(count)))
                for count in (0, CAPACITY - 1, CAPACITY)]
    old = condition_values(state)
    old_values = jnp.stack((old.at[jnp.array([0, 2, 5])].add(-1),
                            old.at[jnp.array([1, 3])].add(-2), old))
    batched_state = jax.tree.map(lambda *values: jnp.stack(values), *variants)
    output = jax.jit(jax.vmap(capture_conditions_from_values))(old_values, batched_state)
    for index, variant in enumerate(variants):
        expected = _sequential_events(variant, np.asarray(old_values[index]))
        for leaf, reference in zip(jax.tree.leaves(output.events), expected, strict=True):
            np.testing.assert_array_equal(leaf[index], reference)

    def append(previous, old_values_for_step):
        """Append one set of changed conditions and return its event buffer."""
        result = capture_conditions_from_values(old_values_for_step, previous)
        return result, result.events

    final, history = jax.jit(lambda initial, values: jax.lax.scan(append, initial, values))(state, old_values)
    expected_state = state
    for index, old_for_step in enumerate(old_values):
        expected = _sequential_events(expected_state, np.asarray(old_for_step))
        for leaf, reference in zip(jax.tree.leaves(history), expected, strict=True):
            np.testing.assert_array_equal(leaf[index], reference)
        expected_state = expected_state.replace(events=jax.tree.unflatten(
            jax.tree.structure(expected_state.events), [jnp.asarray(value) for value in expected]))
    for leaf, reference in zip(jax.tree.leaves(final.events), jax.tree.leaves(expected_state.events), strict=True):
        np.testing.assert_array_equal(leaf, reference)
