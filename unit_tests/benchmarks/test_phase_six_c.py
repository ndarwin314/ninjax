"""Checks for the Phase 6C storage and routing experiments."""
from types import SimpleNamespace

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from ninjax.side.property_effects import _pack_bank, _unpack_bank
from ninjax.teams.construction import make_move
from tools.staged import staged_setup_mask_candidate as setup
from tools.phase_six_a import check_compact_bank
from tools.staged.staged_route_commit import lower_route


def _route(value):
    """Return forwarded, duplicate, and computed values at a stage boundary."""
    changed = value[0] + value[1]
    return value[0], value[1], changed, changed


def test_routing_adapter_preserves_forwarded_and_duplicate_leaves():
    """The reconstructed route has the same values as the scalar function."""
    values = (jnp.arange(3), jnp.arange(3) * 2)
    tree = jax.tree.structure(values)
    audit = {}
    lowered, out_tree, adapter = lower_route(_route, values, tree, audit)
    result = out_tree.unflatten(adapter(lowered.compile(), *values))
    expected = jax.vmap(_route)(values)
    for actual, want in zip(jax.tree.leaves(result), jax.tree.leaves(expected), strict=True):
        np.testing.assert_array_equal(actual, want)
    assert audit["forwarded_leaves"] == 2
    assert audit["repeated_leaves"] == 1
    assert audit["unique_output_bytes"] * 4 == audit["output_bytes"]


def _setup_with_forwarded_key(data):
    """Model the forwarded key, move branch and work flag in queued setup."""
    key, work, branch = data
    metadata = (None, None, work, None, None, None, None, branch, None)
    return metadata, key, work


@pytest.mark.parametrize(("work", "branch", "flag"), [(False, -1, 0), (True, 1, 2), (True, 0, 3)])
def test_compact_setup_preserves_scheduler_flag_and_key(monkeypatch, work, branch, flag):
    """Retain both idle and move bits while forwarding the original typed key."""
    monkeypatch.setattr(setup.staged, "setup_action", _setup_with_forwarded_key)
    values = (jax.random.split(jax.random.key(7), 2), jnp.full(2, work), jnp.full(2, branch))
    tree = jax.tree.structure(values)
    audit = {}
    lowered, adapter = setup.lower_compact_candidate(values, tree, audit)
    outputs, scheduler_flag = setup.split_move_flag(adapter(lowered.compile(), *values))
    assert int(scheduler_flag) == flag
    assert outputs[2] is values[0]
    assert audit["forwarded_leaves"] == 4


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
