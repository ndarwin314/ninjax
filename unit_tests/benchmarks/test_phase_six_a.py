"""Focused checks for Phase 6A compaction and experiment defaults."""
from functools import partial
from types import SimpleNamespace

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from ninjax.teams.construction import make_move
from tools.phase_six_a import configurations, finalists, label, validation_windows
from tools.phase_six_runner import Compiler, compact_update, indices, lower_flat


def _update(values, enabled):
    """Produce deterministic updates, including a different typed PRNG key."""
    keys, data = values
    return jax.vmap(jax.random.fold_in)(keys, enabled.astype(jnp.uint32)), data + 10


@pytest.mark.parametrize("count", [0, 1, 2, 3])
def test_compaction_boundaries(count):
    """Check empty, padded, exact and overflowing selections with typed keys."""
    capacity = 2
    mask = jnp.arange(5) % 2 == 0
    mask &= jnp.cumsum(mask) <= count
    data = (jax.random.split(jax.random.key(42), 5), jnp.arange(5))
    index = partial(indices, capacity=capacity)
    size, positions = jax.jit(index)(mask)
    assert int(size) == count
    if count > capacity:
        np.testing.assert_array_equal(positions, [0, 2])
        return
    function = partial(compact_update, compute=_update)
    with jax.disable_jit(False):
        lowered, _ = lower_flat(function, data, data, positions, size)
        keys, values = lowered.compile()(*jax.tree.leaves((data, data, positions, size)))
    np.testing.assert_array_equal(values, np.where(mask, np.arange(5) + 10, np.arange(5)))
    expected_keys = jax.vmap(jax.random.fold_in)(data[0], jnp.ones(5, jnp.uint32))
    np.testing.assert_array_equal(jax.random.key_data(keys),
                                  np.where(mask[:, None], jax.random.key_data(expected_keys),
                                           jax.random.key_data(data[0])))


def test_default_cases():
    """Keep all Phase 6A damage configurations in the default manifest."""
    planned = configurations(SimpleNamespace(case=None, compact=[256, 1024, 4096]))
    assert [label(config) for config in planned] == [
        "A0", "A1", "A2-256", "A2-1024", "A2-4096",
        "A3-256", "A3-1024", "A3-4096", "A4", "A5-256", "A5-1024", "A5-4096"]


def test_extended_steady_window_keeps_original_complete_suite():
    """Use the extended reference only for the steady part of the sweep."""
    options = SimpleNamespace(both_windows=True, games=98_304, steady_games=180_224, steady_batches=120)
    assert validation_windows(options) == [(120, 180_224), (None, 98_304)]
    options.steady_games = options.steady_batches = None
    assert validation_windows(options) == [(160, 98_304), (None, 98_304)]


def test_flat_compiled_stages_can_chain_abstract_move_metadata():
    """Use the output signature of a custom PyTree across separate lowerings."""
    move = make_move("Double Hit")
    compiler = Compiler()
    try:
        with jax.disable_jit(False):
            first = compiler("first", _echo, move)
            second = compiler("second", _echo, first.output_signature)
            actual = second(first(move))
        np.testing.assert_array_equal(actual.hit_rule, move.hit_rule)
        np.testing.assert_array_equal(actual.secondaries.stats, move.secondaries.stats)
    finally:
        compiler.close()


def _echo(move):
    """Return one normalized Move as a staged result."""
    return move


@pytest.mark.parametrize("best_ms, extra", [(4, [("A7", 1024)]), (5, []), (6, [])])
def test_followup_selection(best_ms, extra):
    """Advance only a strict continuous-batch win alongside both controls."""
    cases = configurations(SimpleNamespace(followup=True))
    assert [label(case) for case in cases] == [
        "A0", "A2-256", "A2-1024", "A6-1024", "A7-1024", "A8-1024"]
    rows = [{"case": label(case), "batch": 80, "median_ms": ms}
            for case, ms in zip(cases, [7, 8, 5, 7, best_ms, 8], strict=True)]
    rows.append({"case": "A8-1024", "batch": 250, "median_ms": 1})
    assert finalists(rows, cases) == [("A0", 0), ("A2", 1024), *extra]
