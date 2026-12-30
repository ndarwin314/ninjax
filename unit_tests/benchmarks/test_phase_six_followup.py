"""Focused checks for device-side damage continuation and empty gating."""
from functools import partial

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from ninjax.moves import multi_hit
from ninjax.records.events import EventKind, emit, gate_events
from ninjax.teams.construction import make_move
from tools import phase_six_runner as runner
from tools.staged import staged_pending_events
from unit_tests.battle.test_battle import neutral_type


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


def _record_damage_switch(state, *, index):
    """Write a switch with an apparent destination."""
    return emit(state, EventKind.SWITCH, 0, detail=index + 1, apparent_after=jnp.int32(4))


def _record_damage_hp(state, *, index):
    """Write an HP row without a switch destination."""
    return emit(state, EventKind.HP, 1, detail=index + 1)


def _record_damage_hit(args, *, index, attacker_idx, **unused):
    """Record a hit and exercise switch-row recovery on the second player."""
    key, state, hits = args
    state = jax.lax.cond(
        attacker_idx == 1,
        partial(_record_damage_switch, index=index),
        partial(_record_damage_hp, index=index),
        state,
    )
    return jax.random.split(key)[0], state, hits + 1


def _keep_damage_result(state, *unused):
    """Preserve the hit-loop result for the staged comparison."""
    return state


@pytest.mark.parametrize(('capacity', 'pending_capacity'), [(1, 1), (4, 16)])
def test_device_pending_damage_matches_control(neutral_type, monkeypatch, capacity, pending_capacity):
    """Compare compact and full fallback paths, event gates, and row recovery."""
    key, state = neutral_type
    events = state.events.replace(
        count=jnp.int32(1), data=state.events.data.at[0].set(7),
        apparent_switch_to=jnp.arange(state.events.data.shape[0]))
    state = state.replace(events=events)
    states = jax.tree.map(lambda x: jnp.stack((x, x, x, x)), state)
    states = jax.vmap(gate_events)(states, jnp.array([True, True, False, True]))
    keys = jax.random.split(key, 4)
    players = jnp.array([0, 1, 0, 1], jnp.int32)
    move = make_move('Surging Strikes').replace(base_power=jnp.array([2]))
    moves = jax.tree.map(lambda x: jnp.stack((x, x, x, x)), move)
    route = (keys, states, players, moves)
    selected = jnp.array([True, True, True, False])
    monkeypatch.setattr(multi_hit, '_attempt_multi_hit', _record_damage_hit)
    monkeypatch.setattr(multi_hit, '_PENDING_HITS', False)
    monkeypatch.setattr(multi_hit, 'finish_damaging_move', _keep_damage_result)
    monkeypatch.setattr(runner.damage, 'finish_damaging_move', _keep_damage_result)
    monkeypatch.setattr(staged_pending_events, '_CAPACITY', pending_capacity)
    with jax.disable_jit(False):
        monkeypatch.setattr(staged_pending_events, 'ENABLED', False)
        expected = jax.jit(partial(runner.device_continuation, capacity=capacity))(route, selected)
        monkeypatch.setattr(staged_pending_events, 'ENABLED', True)
        actual = jax.jit(partial(runner.device_continuation, capacity=capacity))(route, selected)
    for result, reference in zip(jax.tree.leaves(actual), jax.tree.leaves(expected), strict=True):
        if jax.dtypes.issubdtype(result.dtype, jax.dtypes.prng_key):
            result, reference = jax.random.key_data(result), jax.random.key_data(reference)
        np.testing.assert_array_equal(result, reference)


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
