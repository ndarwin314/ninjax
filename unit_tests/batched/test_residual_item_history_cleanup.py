"""Compare cleanup paths with ordered full-history mechanics across lanes."""
from functools import partial

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from ninjax.battle import residuals
from ninjax.enums.abilities import AbilityEnum
from ninjax.enums.field import Weather, WeatherEnum
from ninjax.enums.items import ItemEnum
from ninjax.enums.pokemon import Status, Type
from ninjax.records.events import gate_events
from ninjax.side import item_effects
from ninjax.side.updates import update_active_fields
from unit_tests.battle.test_battle import neutral_type
from unit_tests.batched.test_pending_finish import _prepare_lane


def _history(state, lane):
    """Mix empty, nearly full and full histories with distinct stale slots."""
    event = state.events
    capacity = event.data.shape[0]
    counts = jnp.array([0, capacity - 1, capacity, capacity // 2], jnp.int32)
    event = event.replace(data=jnp.full_like(event.data, 19 + lane),
                          hp_fraction_change=jnp.full_like(event.hp_fraction_change, -.25),
                          apparent_slot=jnp.full_like(event.apparent_slot, -5),
                          apparent_switch_to=jnp.full_like(event.apparent_switch_to, -7),
                          count=counts[(lane // 2) % 4], overflow=(lane // 8) % 2 == 1)
    return gate_events(state.replace(events=event), lane % 2 == 0)


def _ability_lane(state, lane):
    """Create one speed booster and one hydration holder in opposite orders."""
    player = (lane // 2) % 2
    for offset in (0, 1):
        target = (player + offset) % 2
        ability = jnp.where(offset == 0, AbilityEnum.SPEED_BOOST, AbilityEnum.HYDRATION)
        status = jnp.where(offset == 0, Status.NONE, Status.BURN)
        state = update_active_fields(state, target, ability=ability[None], status=status[None])
    state = state.replace(weather=Weather(jnp.int32(WeatherEnum.RAIN), jnp.int32(3)),
                          turn_number=jnp.int32(4))
    return _history(state, lane)


def _callback_ability_lane(state, lane):
    """Cover Shed Skin draws and Slow Start expiry alongside cure and boost."""
    state = _ability_lane(state, lane)
    player = (lane // 2) % 2
    mixed = lane >= 8
    ability = jnp.where(mixed, AbilityEnum.SLOW_START, AbilityEnum.SPEED_BOOST)
    state = update_active_fields(state, player, ability=ability[None])
    ability = jnp.where(mixed, AbilityEnum.SHED_SKIN, AbilityEnum.HYDRATION)
    state = update_active_fields(state, 1 - player, ability=ability[None])
    volatile = state.volatile_status
    timers = volatile.ability_state.slow_start_turns.at[player, 0].set(1)
    return state.replace(volatile_status=volatile.replace(
        ability_state=volatile.ability_state.replace(slow_start_turns=timers)))


def _leftovers_lane(state, lane):
    """Pair Leftovers recovery with a zero-fraction Sitrus reaction."""
    holder = (lane // 2) % 2
    for player in (0, 1):
        hp = state.active_stats(player)[0] // 3
        item = jnp.where(player == holder, ItemEnum.LEFTOVERS, ItemEnum.SITRUS_BERRY)
        state = update_active_fields(state, player, item=item[None], current_hp=hp[None],
                                     ability=jnp.array([AbilityEnum.CHEEK_POUCH]))
    return _history(state, lane)


def _moody_lane(state, lane):
    """Exercise two active holders, capped stages, and skipped holders."""
    for player in (0, 1):
        hp = state.active_field('current_hp', player)
        hp = jnp.where((lane >= 8) & (player == 1), 0, hp)
        state = update_active_fields(state, player, ability=jnp.array([AbilityEnum.MOODY]),
                                     current_hp=hp)
    stages = state.boosts.normal_boosts
    capped = jnp.where(lane >= 8, -6, 0)
    stages = stages.at[0, 1:].set(capped)
    return _history(state.replace(boosts=state.boosts.replace(normal_boosts=stages)), lane)


def _item_lane(state, lane):
    """Alternate active holder, item eligibility and full queue behavior."""
    target = (lane // 2) % 2
    item = jnp.where((lane // 4) % 2 == 0, ItemEnum.WEAKNESS_POLICY, ItemEnum.ABSORB_BULB)
    state = update_active_fields(state, target, item=item[None])
    return _history(state, lane)


def _hp(state, lane, key):
    """Run one residual phase including the holder ordering."""
    del key
    phase = jnp.asarray(residuals.ResidualHPPhase.LEECH_SEED, jnp.int32)
    order = jnp.stack(((lane // 2) % 2, 1 - (lane // 2) % 2))
    return residuals._run_two_holder_hp_phase(state, phase, order)


def _abilities(state, lane, key):
    """Run status cures and Speed Boost while retaining explicit lane keys."""
    order = jnp.stack(((lane // 2) % 2, 1 - (lane // 2) % 2))
    return residuals.residual_abilities(key, state, order=order)


def _leftovers(state, lane, key):
    """Run the residual item phase with both holder orders."""
    del key
    first = (lane // 4) % 2
    return residuals.leftovers(state, order=jnp.stack((first, 1 - first)))


def _moody(state, lane, key):
    """Run Moody in both holder orders with explicit lane keys."""
    first = (lane // 4) % 2
    return residuals.step_moody(key, state, order=jnp.stack((first, 1 - first)))


def _item(state, lane, key):
    """Apply a Water hit to each target with eligible and ineligible damage."""
    del key
    target = (lane // 2) % 2
    move = state.active_moves(1 - target, 0).replace(type=jnp.array([Type.WATER]))
    damage = jnp.where((lane // 8) % 2 == 0, 25, 0)
    return item_effects.after_hit(state, 1 - target, move, damage, jnp.float32(2))


def _execute_flat(*leaves, tree, function):
    """Keep Move validation away from JAX placeholder inputs."""
    states, lanes, keys = jax.tree.unflatten(tree, leaves)
    result = jax.vmap(function)(states, lanes, keys)
    return tuple(jax.tree.leaves(result))


@pytest.mark.parametrize('kind', ['hp', 'abilities', 'item', 'ability_phase', 'leftovers', 'moody'])
def test_residual_item_delta_matches_history(neutral_type, monkeypatch, kind):
    """Compare both variants, including event padding, gates, overflow and keys."""
    key, state = neutral_type
    lanes = jnp.arange(16, dtype=jnp.int32)
    prepare, function, module, flag = {
        'hp': (_prepare_lane, _hp, residuals, 'RESIDUAL_EVENT_DELTAS'),
        'abilities': (_ability_lane, _abilities, residuals, 'RESIDUAL_EVENT_DELTAS'),
        'item': (_item_lane, _item, item_effects, 'ITEM_EVENT_DELTAS'),
        'ability_phase': (_callback_ability_lane, _abilities, residuals, '_PENDING_RESIDUAL_CALLBACKS'),
        'leftovers': (_leftovers_lane, _leftovers, residuals, '_PENDING_RESIDUAL_CALLBACKS'),
        'moody': (_moody_lane, _moody, residuals, '_PENDING_RESIDUAL_CALLBACKS'),
    }[kind]
    if flag == '_PENDING_RESIDUAL_CALLBACKS':
        monkeypatch.setattr(residuals, 'RESIDUAL_EVENT_DELTAS', True)
    else:
        monkeypatch.setattr(residuals, '_PENDING_RESIDUAL_CALLBACKS', False)
    states = jax.vmap(prepare, in_axes=(None, 0))(state, lanes)
    if kind == 'hp':
        states = jax.vmap(_history)(states, lanes)
    keys = jax.vmap(jax.random.fold_in, in_axes=(None, 0))(key, lanes)
    leaves, tree = jax.tree.flatten((states, lanes, keys))
    outputs = []
    for enabled in (False, True):
        monkeypatch.setattr(module, flag, enabled)
        jax.clear_caches()
        result = jax.jit(partial(_execute_flat, tree=tree, function=function))(*leaves)
        outputs.append(jax.block_until_ready(result))
    assert len(outputs[0]) == len(outputs[1])
    for actual, expected in zip(outputs[1], outputs[0], strict=True):
        if jax.dtypes.issubdtype(actual.dtype, jax.dtypes.prng_key):
            actual, expected = jax.random.key_data(actual), jax.random.key_data(expected)
        np.testing.assert_array_equal(actual, expected)
