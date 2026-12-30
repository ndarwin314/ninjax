"""Checks for shared secondary replay padding and diagnostics."""
import pickle

import jax
import pytest
from tools.benchmark_staged_optimizations import pack_device_leaves
import numpy as np

from tools import benchmark_phase_six_secondary as runner


def test_padding_preserves_valid_lanes(tmp_path):
    """Captured input padding preserves all original operands and disables padded rolls."""

    inputs = runner.make_inputs(2, 2)
    leaves, tree = jax.tree.flatten(inputs)
    path = tmp_path / "snapshot.pickle"
    with path.open("wb") as stream:
        pickle.dump((tree, pack_device_leaves(leaves), np.arange(2)), stream)
    padded, valid = runner.load_snapshot(path, 4)
    masked = runner.with_active(padded, valid)
    assert valid == 2
    for original, expanded in zip(jax.tree.leaves(inputs), jax.tree.leaves(padded), strict=True):
        np.testing.assert_array_equal(jax.random.key_data(original) if jax.dtypes.issubdtype(original.dtype, jax.dtypes.prng_key) else original,
                                      jax.random.key_data(expanded[:2]) if jax.dtypes.issubdtype(expanded.dtype, jax.dtypes.prng_key) else expanded[:2])
    np.testing.assert_array_equal(masked[3].secondaries.probabilities[2:], 0)


def test_unpadded_reference_checks_tail():
    """The overlapping final chunk checks every live lane and ignores padding."""

    values = np.arange(8)
    runner.verify_unpadded((values,), values, 7, np.copy, 4)
    changed = values.copy()
    changed[6] = -1
    with pytest.raises(ValueError, match="Padded S0 differs"):
        runner.verify_unpadded((values,), changed, 7, np.copy, 4)
