"""Verify refill lifecycle and deterministic policy streams."""
from types import SimpleNamespace
import json

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from ninjax.battle.types import Phase
from tools import event_refill as refill
from tools import event_rollout_common as common


def test_replace_lanes_padding():
    """Duplicate padding positions must never overwrite a real reset."""
    source = (jnp.array([10, 20, 30]), jnp.array([[1], [2], [3]]))
    updates = (jnp.array([40, 50, 60]), jnp.array([[4], [5], [6]]))
    result = refill.replace_lanes(source, updates, jnp.array([0, 2, 0]),
                                  jnp.array([True, True, False]))
    np.testing.assert_array_equal(result[0], [40, 20, 50])
    np.testing.assert_array_equal(result[1], [[4], [2], [5]])
    keys = jax.random.split(jax.random.key(7), 3)
    updated = jax.random.split(jax.random.key(9), 3)
    result = refill.replace_lanes(keys, updated, jnp.array([0, 2, 0]),
                                  jnp.array([True, True, False]))
    np.testing.assert_array_equal(jax.random.key_data(result),
                                  jax.random.key_data(keys.at[jnp.array([0, 2])].set(updated[:2])))


@pytest.mark.parametrize('pool,tail,steady,expected', [
    (False, None, None, 5), (True, None, None, 5), (False, 1, None, 5), (False, None, 2, 4),
])
def test_complete_game_count(tmp_path, monkeypatch, pool, tail, steady, expected):
    """Preserve game IDs through pooled refill, tail compaction and bounded steady runs."""
    options = SimpleNamespace(width=2, refill_chunk=2, target=1, games=5, output=tmp_path,
                              preinitialize=pool, tail_width=tail, steady_batches=steady)
    monkeypatch.setattr(refill, 'gather_teams', lambda bank, ids: ids)
    monkeypatch.setattr(refill, 'initialize', lambda teams, ids, seed:
                        (jnp.asarray(ids), jax.random.split(jax.random.key(seed), len(ids)), jnp.asarray(ids)))
    monkeypatch.setattr(refill, 'select', lambda state, *args: SimpleNamespace(
        encode=lambda: jnp.zeros((len(state), 2), jnp.int32),
        transformation=jnp.zeros((len(state), 2), jnp.int32)))
    monkeypatch.setattr(refill, 'check_first', lambda *args: 401)

    def step(state, action):
        """One decision ends every battle."""
        events = SimpleNamespace(count=jnp.ones(len(state), jnp.int32), overflow=jnp.zeros(len(state), bool))
        after = SimpleNamespace(phase=jnp.full(len(state), Phase.TERMINAL), battle=SimpleNamespace(events=events))
        keys = jax.random.split(jax.random.key(0), len(state))
        timestep = SimpleNamespace(extras={'legal_action_mask': keys, 'tera_action_mask': state})
        return after, timestep, jnp.ones(len(state), bool)

    # SimpleNamespace is not a JAX PyTree, so exercise a pure array state at scatter.
    monkeypatch.setattr(refill, 'replace_lanes', lambda original, updates, positions, enabled: updates)
    # The lightweight step output exposes only diagnostic fields and cannot be compacted.
    monkeypatch.setattr(refill.jax.tree, 'map', lambda fn, value:
                        tuple(fn(leaf) if not isinstance(leaf, SimpleNamespace) else
                              jnp.zeros(len(fn(leaf.phase)), dtype=jnp.int32) for leaf in value))
    refill.collect_refill(options, None, 5, 42, runner_factory=lambda *args: step)
    summary = json.loads((tmp_path / 'summary.json').read_text())
    assert summary['games'] == 5 and summary['pooled']['decisions'] == expected
    assert summary['complete']
    trace = np.load(tmp_path / 'refill-trace.npz')
    assert sorted(trace['ids'][trace['trace'][:, :, 0].astype(bool)].tolist()) == list(range(expected))
    assert summary['tail_batches'] == int(tail is not None)


def test_refill_rng_matches_original_game_stream(monkeypatch):
    """Moving a game to another lane preserves the prior rollout's random key."""

    def key_bits(keys, *unused):
        """Expose the keys supplied to the policy."""
        return jax.random.key_data(keys)

    monkeypatch.setattr(common, 'choose_actions', key_bits)
    ids = jnp.array([40, 6, 8])
    steps = jnp.array([12, 0, 5])
    base = jax.random.fold_in(jax.random.key(904200), 0xffffffff)
    expected = jnp.stack([jax.random.key_data(jax.random.fold_in(jax.random.fold_in(base, step), game))
                          for game, step in zip(ids, steps, strict=True)])
    actual = common.select(None, None, None, ids, None, 904200, steps)
    np.testing.assert_array_equal(actual, expected)
