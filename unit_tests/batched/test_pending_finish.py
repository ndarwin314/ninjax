"""Compare bounded residual-event history with the full queue."""
from functools import partial

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from ninjax.battle import residuals
from ninjax.battle.environment import Battle
from ninjax.battle.residuals import (ResidualHPPhase, _run_binding_and_salt_hp_phase,
                                     _run_pending_hp_phase, _run_two_holder_hp_phase)
from ninjax.enums.abilities import AbilityEnum
from ninjax.enums.field import Weather, WeatherEnum
from ninjax.enums.items import ItemEnum
from ninjax.enums.pokemon import Status
from ninjax.records.events import CAPACITY, EventKind, gate_events
from ninjax.side.updates import update_active_fields
from tools.benchmark_staged_step import finish
from unit_tests.battle.test_battle import neutral_type


def _prepare_lane(state, lane):
    """Mix ordering, held-item healing, fainting and partially full queues."""
    for player in (0, 1):
        max_hp = state.active_stats(player)[0]
        hp = jnp.where(lane == 3, 1, max_hp // 2 + 1)
        state = update_active_fields(state, player, ability=jnp.array([AbilityEnum.CHEEK_POUCH]),
                                     item=jnp.array([ItemEnum.SITRUS_BERRY]), current_hp=jnp.array([hp]))
    volatile = state.volatile_status
    residuals = volatile.residuals.replace(leech_seed=jnp.ones((2, 1), jnp.int32),
                                          salt_cure=jnp.ones((2, 1), jnp.int32))
    trapping = volatile.trapping.replace(binding_turns=jnp.ones((2, 1), jnp.int32),
                                          binding_divisor=jnp.full((2, 1), 8, jnp.int32))
    history = state.events
    count = jnp.select((lane == 4, lane == 5, lane >= 6),
                       (CAPACITY - 1, CAPACITY, CAPACITY // 2), default=0)
    history = history.replace(data=jnp.full_like(history.data, -9),
                              hp_fraction_change=jnp.full_like(history.hp_fraction_change, -.25),
                              apparent_slot=jnp.full_like(history.apparent_slot, -4),
                              apparent_switch_to=jnp.full_like(history.apparent_switch_to, -5),
                              count=count, overflow=lane == 5)
    return state.replace(weather=Weather(jnp.int32(WeatherEnum.SANDSTORM), jnp.int32(3)),
                         volatile_status=volatile.replace(residuals=residuals, trapping=trapping),
                         events=history)


def _baseline(state, phase, order):
    """Run the per-holder commit control without the faint checkpoint."""
    return jax.lax.cond(phase == ResidualHPPhase.BINDING_AND_SALT,
                        _run_binding_and_salt_hp_phase, _run_two_holder_hp_phase,
                        state, phase, order)


def _evaluate_flat(*leaves, tree, pending):
    """Compile a batched state without passing placeholder values to Move."""
    state, phases, order = jax.tree.unflatten(tree, leaves)
    function = _run_pending_hp_phase if pending else _baseline
    return tuple(jax.tree.leaves(jax.vmap(function)(state, phases, order)))


@pytest.mark.parametrize("gated", [False, True])
def test_pending_residual_phase_preserves_order_and_stale_rows(neutral_type, gated):
    """Check both player orders, overflows, healing, leech, grouped damage and faints."""
    _, state = neutral_type
    lanes = jnp.arange(8)
    state = jax.vmap(_prepare_lane, in_axes=(None, 0))(state, lanes)
    if gated:
        # Reject lanes with both empty history and imminent overflow.
        enabled = (lanes != 3) & (lanes != 4) & (lanes != 5)
        state = jax.vmap(gate_events)(state, enabled)
    phases = jnp.array([ResidualHPPhase.WEATHER, ResidualHPPhase.LEECH_SEED,
                        ResidualHPPhase.BINDING_AND_SALT, ResidualHPPhase.WEATHER,
                        ResidualHPPhase.WEATHER, ResidualHPPhase.WEATHER,
                        ResidualHPPhase.LEECH_SEED, ResidualHPPhase.BINDING_AND_SALT], jnp.int32)
    order = jnp.stack((lanes % 2, 1 - lanes % 2), axis=1)
    leaves, tree = jax.tree.flatten((state, phases, order))
    with jax.disable_jit(False):
        baseline = jax.jit(partial(_evaluate_flat, tree=tree, pending=False))(*leaves)
        actual = jax.jit(partial(_evaluate_flat, tree=tree, pending=True))(*leaves)
    for before, after in zip(baseline, actual, strict=True):
        np.testing.assert_array_equal(before, after)
    result = jax.tree.unflatten(jax.tree.structure(state), actual)
    np.testing.assert_array_equal(result.events.kind[0, :8],
                                  [EventKind.HP, EventKind.ITEM, EventKind.HP, EventKind.HP] * 2)
    assert result.events.count[0] == 8
    assert result.events.count[4] == (CAPACITY - 1 if gated else CAPACITY)
    assert bool(result.events.overflow[4]) == (not gated)
    assert result.events.overflow[5]
    np.testing.assert_array_equal(result.events.apparent_switch_to, -5)


@pytest.mark.parametrize("flag", ["_PENDING_FINISH", "_PENDING_RESIDUAL_CALLBACKS"])
def test_pending_residual_phase_matches_staged_finish(neutral_type, monkeypatch, flag):
    """Exercise the real staged finish, including its key and faint checkpoints."""
    key, battle = neutral_type
    env = Battle(teams=battle.team)
    episode, _ = env.reset(key)
    prepared = _prepare_lane(episode.battle_with_writer(), jnp.int32(6))
    if flag == '_PENDING_RESIDUAL_CALLBACKS':
        prepared = update_active_fields(prepared, 0, ability=jnp.array([AbilityEnum.SHED_SKIN]),
                                        status=jnp.array([Status.BURN]))
        prepared = update_active_fields(prepared, 1, item=jnp.array([ItemEnum.LEFTOVERS]),
                                        ability=jnp.array([AbilityEnum.MOODY]))
    episode = episode.store_battle(prepared).replace(
                              acting_player_mask=jnp.zeros(2, bool), field_pending=jnp.bool_(True))
    inputs = (episode, jnp.bool_(False), jnp.bool_(True), jnp.bool_(True))
    run_group = residuals._run_static_hp_residual_group

    monkeypatch.setattr(residuals, '_PENDING_HP_GROUPS', False)
    monkeypatch.setattr(residuals, '_PENDING_FINISH', False)
    monkeypatch.setattr(residuals, '_PENDING_RESIDUAL_CALLBACKS', False)
    try:
        results = []
        for enabled in (False, True):
            monkeypatch.setattr(residuals, flag, enabled)
            monkeypatch.setattr(residuals, 'RESIDUAL_EVENT_DELTAS', True)
            run_group.clear_cache()
            with jax.disable_jit(False):
                compiled_finish = jax.jit(finish)
                results.append(compiled_finish(inputs))
            # Force the next outer trace to pick up the changed group setting.
            compiled_finish.clear_cache()
    finally:
        run_group.clear_cache()

    baseline, actual = results
    assert actual[0].turn == episode.turn + 1
    assert actual[0].event_history.count > episode.event_history.count
    baseline_views = env.observe(baseline[0]).transitions
    actual_views = env.observe(actual[0]).transitions
    expected_leaves = jax.tree.leaves((baseline, baseline_views))
    actual_leaves = jax.tree.leaves((actual, actual_views))
    for before, after in zip(expected_leaves, actual_leaves, strict=True):
        if jax.dtypes.issubdtype(before.dtype, jax.dtypes.prng_key):
            before, after = jax.random.key_data(before), jax.random.key_data(after)
        np.testing.assert_array_equal(before, after)
