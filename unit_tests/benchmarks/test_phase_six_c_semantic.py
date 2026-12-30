"""Semantic comparison tests for the Phase 6C representations."""
import jax
import jax.numpy as jnp
import numpy as np
import pytest

from flax import struct
from ninjax.side.property_effects import _pack_bank
from tools.phase_six_c_parity import canonicalize, canonicalize_batched, compare, convert_legacy_batch, load, save
from unit_tests.battle.test_battle import neutral_type


@struct.dataclass
class Episode:
    """Minimal episode holding the real battle and a typed PRNG key."""
    battle: object
    key: object


def test_semantic_snapshot_decodes_saved_move_buffers(neutral_type, tmp_path):
    """Compare decoded records, normal battle leaves and typed keys."""
    _, battle = neutral_type
    bank = battle.active_moves(0)
    single = jax.tree.map(lambda x: x[0], bank)
    battle = battle.replace(
        original_moves=battle.original_moves.at[0].set(_pack_bank(bank)),
        last_executed_move=_pack_bank(single),
        called_continuations=battle.called_continuations.at[1].set(_pack_bank(single)))
    state = Episode(battle, jax.random.key(9))
    reference = canonicalize(state, jnp.int32(3), jnp.bool_(True))
    path = tmp_path / 'snapshot.pickle'
    save(path, reference)
    assert compare(reference, load(path)) == []
    changed = state.replace(key=jax.random.key(10))
    assert any('key' in name for name in compare(reference, canonicalize(changed, jnp.int32(3), jnp.bool_(True))))
    changed_impl = state.replace(key=jax.random.key(9, impl='rbg'))
    assert any(name.endswith('#key_impl') for name in compare(
        reference, canonicalize(changed_impl, jnp.int32(3), jnp.bool_(True))))
    altered = battle.replace(last_executed_move=battle.last_executed_move.at[0].add(1))
    assert any('last_executed_move' in name for name in compare(
        reference, canonicalize(state.replace(battle=altered), jnp.int32(3), jnp.bool_(True))))


def test_semantic_compare_accepts_only_stat_storage_width_changes():
    """Values must match and unrelated dtype changes must be reported."""
    reference = {'.boost_stages': np.array([-1, 0, 2], np.int32),
                 '.current_pp': np.array([3], np.int32)}
    narrow = {'.boost_stages': np.array([-1, 0, 2], np.int8),
              '.current_pp': np.array([3], np.int32)}
    assert compare(reference, narrow) == []
    narrow['.boost_stages'] = np.array([-1, 0, 3], np.int8)
    assert compare(reference, narrow) == ['.boost_stages']
    narrow['.boost_stages'] = np.array([-1, 0, 2], np.int8)
    narrow['.current_pp'] = np.array([3], np.int8)
    assert compare(reference, narrow) == ['.current_pp']
    del narrow['.current_pp']
    assert compare(reference, narrow) == ['.current_pp']


def test_batched_semantic_matches_individual_lanes(neutral_type):
    """The batch decoder compares every field for every lane."""
    _, battle = neutral_type
    state = Episode(battle, jax.random.key(9))
    batched = jax.tree.map(lambda x: jnp.stack((jnp.asarray(x), jnp.asarray(x))), state)
    result = canonicalize_batched(batched, jnp.array([3, 3]), jnp.array([True, True]))
    single = canonicalize(jax.tree.map(jnp.asarray, state), jnp.int32(3), jnp.bool_(True))
    assert compare(single, {path: value if path.endswith('#key_impl') else value[0]
                            for path, value in result.items()}) == []


def test_legacy_batch_conversion_checks_saved_ranges(neutral_type):
    """Legacy records convert without changing semantics and reject overflow."""
    _, battle = neutral_type
    if battle.original_moves.dtype != jnp.int32:
        return
    state = Episode(battle, jax.random.key(9))
    batched = jax.tree.map(lambda x: jnp.stack((jnp.asarray(x), jnp.asarray(x))), state)
    converted = convert_legacy_batch(batched)
    inputs = (jnp.array([3, 3]), jnp.array([True, True]))
    assert compare(canonicalize_batched(batched, *inputs), canonicalize_batched(converted, *inputs)) == []
    bank = battle.active_moves(0)
    leaves, _ = jax.tree_util.tree_flatten_with_path(bank)
    offset = 0
    for path, value in leaves:
        if jax.tree_util.keystr(path).endswith('.boost_stages'):
            break
        offset += value.size
    altered = batched.battle.original_moves.at[1, 0, offset].set(128)
    bad = batched.replace(battle=batched.battle.replace(original_moves=altered))
    with pytest.raises(ValueError, match='safe compact range'):
        convert_legacy_batch(bad)
