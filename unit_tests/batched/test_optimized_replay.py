"""Check the fresh replay compiler and scheduler flag boundary on CPU."""
from functools import partial
from types import SimpleNamespace
from typing import NamedTuple

import jax

import jax.numpy as jnp
import pytest

from tools import benchmark_optimized_step as replay


def setup_action(branch):
    """Match setup's metadata positions with a minimal per-lane payload."""
    return (branch, branch, branch >= 0, branch, False), branch, branch


def after_setup(data):
    """Consume only the lane values, excluding the batch-wide scheduling flag."""
    metadata, key, state = data
    return metadata[3] + key + state


@pytest.mark.jit
@pytest.mark.parametrize("queue_only", [True, False])
def test_setup_flag_is_only_exposed_to_scheduler(monkeypatch, tmp_path, queue_only):
    """Compile odd-width setup, then check both the next stage and replay ABI."""
    monkeypatch.setattr(replay.bench, "setup_action", setup_action)
    bounds = {}
    lower = partial(replay.lower_stage, boundaries=bounds, queue_only=queue_only)
    options = SimpleNamespace(output=tmp_path / "compile.json", mapping="vmap")
    report = {"stages": {}}
    lanes = jnp.array([-1, 0, 1, 2, 0])
    compiled, tree = replay.bench.compile_stages(
        ((setup_action, after_setup),), options=options, report=report,
        arguments=lanes, lower_stage=lower)
    (_, start), (_, finish) = compiled[0]
    values = start(lanes)
    assert len(values) == bounds["setup_action"].num_leaves + 1
    assert int(values[-1]) == 3
    assert int(start(jnp.full_like(lanes, -1))[-1]) == 0
    assert int(start(jnp.ones_like(lanes))[-1]) == 2
    assert jnp.array_equal(tree.unflatten(finish(*values[:-1])), lanes * 3)


class Episode(NamedTuple):
    """Minimal fixture with an immutable typed key."""

    key: jax.Array

    def replace(self, **updates):
        """Mirror the episode update used by the fixture bank."""
        return self._replace(**updates)


@pytest.mark.parametrize("width", [1, 5, 9])
@pytest.mark.parametrize("one_move", [False, True])
def test_fixture_key_and_action_order(width, one_move):
    """Match the original lane-by-lane random keys for partial cycles."""
    bank = [(Episode(jax.random.key(i)), jnp.int32(i)) for i in range(4)]
    switch = bank[2] if one_move else None
    episode, actions = replay.moves.fixture_lanes(bank, width, switch=switch)
    for lane in range(width):
        original, action = switch if one_move and lane else bank[lane % 4]
        key = jax.random.fold_in(original.key, lane) if lane >= 4 else original.key
        assert jnp.array_equal(jax.random.key_data(episode.key[lane]), jax.random.key_data(key))
        assert actions[lane] == action
