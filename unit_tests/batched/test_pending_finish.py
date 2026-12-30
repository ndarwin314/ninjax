"""Compare bounded residual-event history with the full queue."""
from functools import partial

import jax
import jax.numpy as jnp
import numpy as np

from ninjax.battle.residuals import (ResidualHPPhase, _run_binding_and_salt_hp_phase,
                                     _run_pending_hp_phase, _run_two_holder_hp_phase)
from ninjax.enums.abilities import AbilityEnum
from ninjax.enums.field import Weather, WeatherEnum
from ninjax.enums.items import ItemEnum
from ninjax.records.events import CAPACITY, EventKind
from ninjax.side.updates import update_active_fields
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
    """Run the original full-history holder loop without the faint checkpoint."""
    return jax.lax.cond(phase == ResidualHPPhase.BINDING_AND_SALT,
                        _run_binding_and_salt_hp_phase, _run_two_holder_hp_phase,
                        state, phase, order)


def _evaluate_flat(*leaves, tree, pending):
    """Compile a batched state without passing placeholder values to Move."""
    state, phases, order = jax.tree.unflatten(tree, leaves)
    function = _run_pending_hp_phase if pending else _baseline
    return tuple(jax.tree.leaves(jax.vmap(function)(state, phases, order)))


def test_pending_residual_phase_preserves_order_and_stale_rows(neutral_type):
    """Check both player orders, overflows, healing, leech, grouped damage and faints."""
    _, state = neutral_type
    lanes = jnp.arange(8)
    state = jax.vmap(_prepare_lane, in_axes=(None, 0))(state, lanes)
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
    assert result.events.overflow[4]
    assert result.events.overflow[5]
    np.testing.assert_array_equal(result.events.apparent_switch_to, -5)
