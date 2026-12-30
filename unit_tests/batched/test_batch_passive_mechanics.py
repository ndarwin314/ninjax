"""Opt-in batched and scanned compatibility checks."""
import jax
import jax.numpy as jnp
import numpy as np
import pytest

from ninjax.battle.residuals import (
    ResidualHPGroup,
    ResidualHPPhase,
    residual_abilities,
    run_hp_residual_group,
    run_hp_residuals,
)
from ninjax.enums.abilities import AbilityEnum as A
from ninjax.enums.field import Weather, WeatherEnum
from ninjax.enums.items import ItemEnum as I
from ninjax.enums.pokemon import StatEnum, Status
from ninjax.moves.effects import after_every_hit
from ninjax.records.events import EventKind
from ninjax.side.item_effects import update_items
from ninjax.side.stat_effects import stat_changes
from ninjax.teams.construction import make_move
from unit_tests.battle.test_battle import neutral_type
from unit_tests.reference.test_passive_mechanics import configure


@pytest.mark.jit
def test_passive_helpers_jit_vmap_scan(neutral_type):
    """New passive transitions preserve every state leaf under JAX transforms."""
    key, state = neutral_type
    state = configure(state, {'ability': 'Shed Skin', 'defender': 'Defiant', 'item': 'Lum Berry', 'status': 'tox'})

    def update(carry, unused):
        """Use explicit keys and immutable state through item/ability updates."""
        key, state = carry
        key, state = residual_abilities(key, update_items(state))
        state = stat_changes(state, 1, jnp.array([2]), jnp.array([-1]), True)
        return (key, state), state.active.status
    (_, final), _ = jax.jit(lambda k, s: jax.lax.scan(update, (k, s), None, length=2))(key, state)
    assert final.active.status[0, 0] == Status.NONE
    assert final.active.item[0, 0] == I.NONE
    assert final.boosts.normal_boosts[1, 1] == 4
    batch = jax.tree.map(lambda x: jnp.stack((x, x)), state)
    out = jax.jit(jax.vmap(update_items))(batch)
    assert jnp.all(out.active.status[:, 0, 0] == Status.NONE)
    assert not jnp.any(out.events.overflow)


@pytest.mark.jit
def test_defender_hit_boosts_vmap(neutral_type):
    """Apply each lane's stat reaction and preserve Weak Armor's event order."""
    key, state = neutral_type
    abilities = (A.WEAK_ARMOR, A.ANGER_POINT, A.THERMAL_EXCHANGE, A.WATER_COMPACTION, A.JUSTIFIED, A.RATTLED)
    moves = ('Tackle', 'Tackle', 'Flamethrower', 'Surf', 'Dark Pulse', 'Shadow Ball')
    states = [state.replace(team=state.team.replace(ability=state.team.ability.at[1, 0, 0].set(ability)))
              for ability in abilities]
    states = jax.tree.map(lambda *leaves: jnp.stack(leaves), *states)
    moves = jax.tree.map(lambda *leaves: jnp.stack(leaves), *map(make_move, moves))
    apply = jax.jit(jax.vmap(after_every_hit, in_axes=(None, 0, None, 0, 0)))
    _, out = apply(key, states, 0, moves, jnp.array([False, True, False, False, False, False]))

    assert jnp.array_equal(out.boosts.normal_boosts[:, 1, :], jnp.array([
        [0, 0, -1, 0, 0, 2], [0, 6, 0, 0, 0, 0], [0, 1, 0, 0, 0, 0],
        [0, 0, 2, 0, 0, 0], [0, 1, 0, 0, 0, 0], [0, 0, 0, 0, 0, 1],
    ]))
    assert jnp.array_equal(out.events.count, jnp.array([2, 1, 1, 1, 1, 1]))
    assert jnp.all(out.events.kind[0, :2] == EventKind.BOOST)
    assert jnp.array_equal(out.events.detail[0, :2], jnp.array([StatEnum.DEFENSE, StatEnum.SPEED]))
    assert out.events.detail[-1, 0] == StatEnum.SPEED


@pytest.mark.jit
def test_scheduled_residual_groups_vmap(neutral_type):
    """Match the phase-list reference for each group in a different lane."""
    _, state = neutral_type
    v = state.volatile_status
    state = state.replace(
        weather=Weather(WeatherEnum.SANDSTORM, 3), toxic_counter=jnp.array([[2], [0]]),
        team=state.team.replace(
            ability=state.team.ability.at[0, 0, 0].set(A.BAD_DREAMS),
            status=state.team.status.at[0, 0, 0].set(Status.TOXIC).at[1, 0, 0].set(Status.SLEEP),
        ),
        volatile_status=v.replace(residuals=v.residuals.replace(salt_cure=v.residuals.salt_cure.at[1, 0].set(1))),
    )
    phase = ResidualHPPhase
    expected_phases = (
        (phase.WEATHER, phase.WISH, phase.GRASSY_TERRAIN),
        (phase.AQUA_RING, phase.INGRAIN, phase.LEECH_SEED, phase.POISON, phase.BURN, phase.CURSE),
        (phase.BINDING_AND_SALT,),
        (phase.BAD_DREAMS,),
    )
    order = jnp.array([1, 0], jnp.int32)
    groups = jnp.array(tuple(ResidualHPGroup), jnp.int32)
    run = jax.jit(jax.vmap(run_hp_residual_group, in_axes=(None, None, 0)))
    actual = jax.device_get(run(state, order, groups))
    for lane, phases in enumerate(expected_phases):
        with jax.disable_jit():
            expected = jax.device_get(run_hp_residuals(state, phases, order))
            specialized = jax.device_get(run_hp_residual_group(state, order, ResidualHPGroup(lane)))
        assert expected.events.count > 0
        for values, static, scalar in zip(jax.tree.leaves(actual), jax.tree.leaves(specialized),
                                          jax.tree.leaves(expected), strict=True):
            np.testing.assert_array_equal(values[lane], scalar)
            np.testing.assert_array_equal(static, scalar)
