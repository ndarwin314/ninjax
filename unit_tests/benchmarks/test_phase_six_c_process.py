"""Verify semantic conversion between independent process representations."""
import os
from pathlib import Path
import subprocess
import sys

import jax
import jax.numpy as jnp
import pytest

from ninjax.side.property_effects import _pack_bank
from tools.phase_six_c_parity import canonicalize_batched, save
from unit_tests.battle.test_battle import neutral_type
from unit_tests.benchmarks.test_phase_six_c_semantic import Episode


@pytest.mark.parametrize('stats,saved', [('0', '0'), ('1', '0'), ('0', '1'), ('1', '1')])
def test_cross_process_conversion(neutral_type, tmp_path, stats, saved):
    """Convert the same legacy data and compare every semantic field and key."""
    if os.environ.get('NINJAX_COMPACT_SAVED_MOVES', '0') != '0':
        pytest.skip('The source fixture must use legacy saved records')
    _, battle = neutral_type
    moves = battle.team.moves
    moves = moves.replace(boost_stages=moves.boost_stages.at[0, 0, 0, 0].set(-3),
                          self_stat=moves.self_stat.at[1, 1, 1, 0].set(7))
    battle = battle.replace(team=battle.team.replace(moves=moves))
    bank = battle.active_moves(0)
    single = jax.tree.map(lambda value: value[0], bank)
    battle = battle.replace(
        original_moves=battle.original_moves.at[0].set(_pack_bank(bank)),
        last_executed_move=_pack_bank(single),
        called_continuations=battle.called_continuations.at[1].set(_pack_bank(single)))
    episode = Episode(battle, jax.random.key(42))
    batched = jax.tree.map(lambda value: jnp.stack((jnp.asarray(value), jnp.asarray(value))), episode)
    source = tmp_path / 'source.pickle'
    expected = tmp_path / 'expected.pickle'
    save(source, jax.device_get(batched))
    save(expected, canonicalize_batched(batched, jnp.array([7, 8]), jnp.array([True, False])))
    program = """
import sys
import jax.numpy as jnp
from tools.phase_six_c_parity import canonicalize_batched, compare, convert_legacy_batch, load
state = convert_legacy_batch(load(sys.argv[1]))
actual = canonicalize_batched(state, jnp.array([7, 8]), jnp.array([True, False]))
differences = compare(load(sys.argv[2]), actual)
assert not differences, differences
"""
    environment = os.environ.copy()
    environment.update(NINJAX_COMPACT_STAT_EFFECTS=stats, NINJAX_COMPACT_SAVED_MOVES=saved,
                       JAX_PLATFORMS='cpu')
    completed = subprocess.run([sys.executable, '-c', program, str(source), str(expected)],
                               cwd=Path(__file__).resolve().parents[2], env=environment,
                               text=True, capture_output=True, timeout=90)
    assert completed.returncode == 0, completed.stderr
