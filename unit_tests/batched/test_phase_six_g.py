"""Check event-only writers with independent inputs and exact ordered outputs."""
import jax
import jax.numpy as jnp
import numpy as np
import pytest

from tools import phase_six_g as screen


@pytest.mark.parametrize("case", screen.CASES)
def test_ordered_writer(case):
    """Exercise inactive, sparse, saturated, sticky and overflow lanes."""
    events, items = screen.fixture(11, 8, .4, capacity=8)
    expected = screen.oracle(events, items)
    exe, _ = screen.build(case, events, items)
    original = screen.prepare(events, case)
    fresh = jax.tree.map(jnp.copy, original) if case == "R12" else original
    # Batched pytest disables JIT by default. AOT executables require it.
    with jax.disable_jit(False):
        result = screen.invoke(exe, fresh, jax.device_put(items), case)
    for actual, wanted in zip(jax.tree.leaves(result), jax.tree.leaves(expected), strict=True):
        np.testing.assert_array_equal(actual, wanted)
    if case == "R12":
        for x, y in zip(jax.tree.leaves(events), jax.tree.leaves(original), strict=True):
            np.testing.assert_array_equal(x, y)


def test_grouped_ref_disallows_wraparound_aliases():
    """Never send two pending rows to a single ref destination."""
    events, items = screen.fixture(8, 9, .7, capacity=8)
    with pytest.raises(ValueError, match="capacity"):
        screen.grouped_ref(events, items)
