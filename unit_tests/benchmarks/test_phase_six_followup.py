"""Focused checks for device-side damage continuation and empty gating."""
from functools import partial

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from tools import phase_six_runner as runner


@pytest.mark.parametrize(
    ("eligible", "continuing", "capacity"),
    [
        ([False, False, False, False], [True, True, True, True], 2),
        ([True, True, False, False], [False, False, False, False], 2),
        ([True, True, True, False], [True, False, True, False], 2),
        ([True, True, True, True], [True, True, True, False], 2),
    ],
)
def test_device_continuation_parity(monkeypatch, eligible, continuing, capacity):
    """Preserve lane order and typed keys for empty, padded, exact and overflow paths."""
    eligible = jnp.asarray(eligible)
    continuing = jnp.asarray(continuing)
    keys = jax.random.split(jax.random.key(7), 4)
    values = jnp.arange(4, dtype=jnp.int32)
    route = (keys, values, continuing, jnp.zeros(4, dtype=jnp.int32))

    def update(keys, data, enabled):
        """Apply a deterministic update to selected lanes."""
        updated_keys = jax.vmap(jax.random.fold_in)(keys, enabled.astype(jnp.uint32))
        updated = (updated_keys, data + enabled.astype(jnp.int32))
        return runner.select_lanes(enabled, updated, (keys, data))

    def first_hit(route, selected):
        """Apply first-hit work and select lanes requiring continuation."""
        carry = update(route[0], route[1], selected)
        return carry, selected & route[2]

    def continue_group(operands, enabled):
        """Apply continuation only to real gathered lanes."""
        carry, continuing, _ = operands
        return update(*carry, enabled & continuing)

    def finish_hits(route, selected, carry):
        """Keep first-hit and continuation updates on selected lanes."""
        return runner.select_lanes(selected, carry, route[:2])

    def full_group(route, selected):
        """Compute the same result as first hit plus continuation."""
        first = update(route[0], route[1], selected)
        return update(*first, selected & route[2])

    monkeypatch.setattr(runner, "first_hit", first_hit)
    monkeypatch.setattr(runner, "continue_group", continue_group)
    monkeypatch.setattr(runner, "finish_hits", finish_hits)
    monkeypatch.setattr(runner, "multi_group", full_group)
    with jax.disable_jit(False):
        result = jax.jit(partial(runner.device_continuation, capacity=capacity))(route, eligible)
    expected = full_group(route, eligible)
    np.testing.assert_array_equal(result[1], expected[1])
    np.testing.assert_array_equal(jax.random.key_data(result[0]), jax.random.key_data(expected[0]))


def test_any_eligible_handles_empty_and_live_batches():
    """The batch-wide gate reflects whether any lane requires damage."""
    assert not bool(jax.jit(runner.any_eligible)(jnp.array([False, False])))
    assert bool(jax.jit(runner.any_eligible)(jnp.array([False, True])))


@pytest.mark.parametrize("case", ["A6", "A7", "A8"])
@pytest.mark.parametrize("live", [False, True])
def test_damage_stage_flat_state(monkeypatch, case, live):
    """Preserve the context and every state leaf across the compiled stage interface."""
    x = jnp.arange(4)
    selected = (x % 2 == 0) & live
    data = (x, (x, (x + 1, x + 2), x, x), selected)
    leaves, tree = jax.tree.flatten(data)

    def extract(*values, tree):
        """Stand in for the production queue operand extraction."""
        return tree.unflatten(values)[1:]

    def first(route, eligible):
        """Create a carry with no subsequent hit."""
        return route[:2], jnp.zeros_like(eligible)

    def finish(carry, player, move):
        """Make the finalization visible on all eligible leaves."""
        return jax.tree.map(lambda value: value + 10, carry)

    monkeypatch.setattr(runner, "flat_operands", extract)
    monkeypatch.setattr(runner, "first_hit", first)
    monkeypatch.setattr(runner, "continue_group", lambda operands, enabled, **kwargs: operands[0])
    monkeypatch.setattr(runner.damage, "finish_hit_sequence", finish)
    monkeypatch.setattr(runner, "multi_group", lambda route, eligible: finish(route[:2], *route[2:]))
    compiler = runner.Compiler()
    try:
        stage = runner.build_damage(case, 2, tree, leaves, None, compiler)
        outputs = stage(*leaves)
        assert len(outputs) == 4
        np.testing.assert_array_equal(outputs[0], x)
        for i, result in enumerate(outputs[1:]):
            np.testing.assert_array_equal(result, x + i + 10 * selected)
    finally:
        compiler.close()
