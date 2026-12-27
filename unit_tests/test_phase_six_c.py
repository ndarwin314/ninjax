"""Checks for the Phase 6C storage and routing experiments."""
from types import SimpleNamespace

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from ninjax.side.property_effects import _pack_bank, _unpack_bank
from ninjax.teams.construction import make_move
from tools.phase_six_a import check_compact_bank
from tools.staged_route_commit import lower_route


def _route(value):
    """Return forwarded, duplicate, and computed values at a stage boundary."""
    changed = value[0] + value[1]
    return value[0], value[1], changed, changed


def test_routing_adapter_preserves_forwarded_and_duplicate_leaves():
    """The reconstructed route has the same values as the scalar function."""
    values = (jnp.arange(3), jnp.arange(3) * 2)
    tree = jax.tree.structure(values)
    lowered, out_tree, adapter = lower_route(_route, values, tree)
    result = out_tree.unflatten(adapter(lowered.compile(), *values))
    expected = jax.vmap(_route)(values)
    for actual, want in zip(jax.tree.leaves(result), jax.tree.leaves(expected), strict=True):
        np.testing.assert_array_equal(actual, want)


@pytest.mark.parametrize("name", ["Tackle", "Flame Charge", "Tri Attack"])
def test_saved_move_roundtrip(name):
    """Packed moves recover all field shapes, values, dtypes and float bits."""
    move = make_move(name)
    packed = jax.jit(_pack_bank)(move)
    restored = jax.jit(_unpack_bank)(packed, move)
    for before, after in zip(jax.tree.leaves(move), jax.tree.leaves(restored), strict=True):
        assert before.dtype == after.dtype and before.shape == after.shape
        np.testing.assert_array_equal(np.asarray(before).view(np.uint8), np.asarray(after).view(np.uint8))


def test_bank_range_preflight():
    """Reject invalid compact fields, including Growth's derived stages."""
    move = make_move("Growth")
    bank = (None, move, None, None)
    check_compact_bank(bank)
    invalid = SimpleNamespace(**{field: getattr(move, field) for field in
        ("boost_stat", "boost_stages", "self_stat", "self_stages", "secondaries", "identifier")})
    invalid.boost_stages = jnp.full_like(move.boost_stages, 64, dtype=jnp.int32)
    with pytest.raises(ValueError, match="Growth"):
        check_compact_bank((None, invalid, None, None))
