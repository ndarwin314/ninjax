"""Ogerpon's Tera form, aspect and mask move behavior."""
import jax.numpy as jnp

from ninjax.ability_effects import start_ability
from ninjax.battle.terastallization import tera_eligible, terastallize
from ninjax.calculations.damage import stab_damage_modifier
from ninjax.enums.abilities import AbilityEnum as A
from ninjax.enums.field import Terrain, TerrainEnum, Weather, WeatherEnum
from ninjax.enums.items import ItemEnum as I
from ninjax.enums.moves import MoveType
from ninjax.enums.pokemon import FormEnum as F, StatEnum, Type
from ninjax.moves.properties import effective_move
from ninjax.moves.routing import prepare_hit_move
from ninjax.records.events import Cause, EventKind
from ninjax.side.updates import add_boosts, update_active_fields
from ninjax.teams.construction import make_move
from unit_tests.battle.test_battle import neutral_type


def test_ogerpon_mask_tera_and_reentry(neutral_type):
    """A matching Wellspring Ogerpon changes form and starts its aspect."""
    _, state = neutral_type
    state = update_active_fields(state, 0, species=jnp.array([1017]),
        form=jnp.array([F.OGERPON_WELLSPRING]), item=jnp.array([I.WELLSPRING_MASK]),
        tera_type=jnp.array([Type.WATER]))
    assert tera_eligible(state)[0]
    state = terastallize(state, 0)
    assert state.active.form[0, 0] == F.OGERPON_WELLSPRING_TERA
    assert state.active.ability[0, 0] == A.EMBODY_ASPECT_WELLSPRING
    assert state.boosts.normal_boosts[0, StatEnum.SPECIAL_DEFENSE] == 1
    assert effective_move(state, 0, make_move('Ivy Cudgel')).type[0] == Type.WATER
    state = start_ability(state, 0, entering=True)
    assert state.boosts.normal_boosts[0, StatEnum.SPECIAL_DEFENSE] == 2


def test_ogerpon_rejects_mismatched_tera_type(neutral_type):
    """An Ogerpon mask requires its corresponding Tera type."""
    _, state = neutral_type
    state = update_active_fields(state, 0, species=jnp.array([1017]),
        form=jnp.array([F.OGERPON_WELLSPRING]), item=jnp.array([I.WELLSPRING_MASK]),
        tera_type=jnp.array([Type.FIRE]))
    assert not tera_eligible(state)[0]


def test_stellar_stab_uses_one_time_type_boost():
    """Stellar gives a one-time bonus that depends on the user's base types."""
    types = jnp.array([Type.FIRE, Type.NONE])
    assert stab_damage_modifier(types, Type.STELLAR, True, A.NONE, Type.FIRE, True) == 8192
    assert stab_damage_modifier(types, Type.STELLAR, True, A.NONE, Type.WATER, True) == 4915
    assert stab_damage_modifier(types, Type.STELLAR, True, A.NONE, Type.WATER, False) == 4096


def test_terapagos_enters_stellar_and_changes_starstorm(neutral_type):
    """Terapagos gains its Stellar HP, clears the field, and changes Starstorm."""
    key, state = neutral_type
    state = update_active_fields(state, 0, species=jnp.array([1024]),
        form=jnp.array([F.TERAPAGOS_TERASTAL]), ability=jnp.array([A.TERA_SHELL]),
        type_list=jnp.array([Type.NORMAL, Type.NONE]), tera_type=jnp.array([Type.STELLAR]))
    state = state.replace(weather=Weather(WeatherEnum.RAIN, 3), terrain=Terrain(TerrainEnum.GRASSY, 3))
    previous_max = state.active_stats(0)[0]
    previous_hp = state.active_field('current_hp', 0)[0]
    assert tera_eligible(state)[0]
    state = terastallize(state, 0)
    assert state.active.form[0, 0] == F.TERAPAGOS_STELLAR
    assert state.ability[0, 0] == A.TERAFORM_ZERO
    assert state.weather.weather == WeatherEnum.NONE
    assert state.terrain.terrain == TerrainEnum.NONE
    events = state.events.unpack()
    field = events.valid & ((events.kind == EventKind.WEATHER) | (events.kind == EventKind.TERRAIN))
    assert events.kind[field].tolist() == [EventKind.WEATHER, EventKind.TERRAIN]
    assert events.before[field].tolist() == [WeatherEnum.RAIN, TerrainEnum.GRASSY]
    assert events.after[field].tolist() == [WeatherEnum.NONE, TerrainEnum.NONE]
    assert events.source[field].tolist() == [0, 0]
    assert events.cause[field].tolist() == [Cause.OTHER, Cause.OTHER]
    assert state.active_field('current_hp', 0)[0] - previous_hp == state.active_stats(0)[0] - previous_max
    assert jnp.array_equal(state.effective_types(0), jnp.array([Type.NORMAL, Type.NONE]))
    state = add_boosts(state, 0, StatEnum.ATTACK, 6)
    _, move = prepare_hit_move(key, state, 0, make_move('Tera Starstorm'))
    assert move.type[0] == Type.STELLAR
    assert move.move_type[0] == MoveType.PHYSICAL


def test_stellar_tera_blast_properties(neutral_type):
    """Stellar Tera Blast gets 100 power and lowers both attacking stats."""
    _, state = neutral_type
    state = update_active_fields(state, 0, tera_type=jnp.array([Type.STELLAR]))
    move = effective_move(terastallize(state, 0), 0, make_move('Tera Blast'))
    assert move.type[0] == Type.STELLAR
    assert move.base_power[0] == 100
    assert list(move.self_stat[:2]) == [StatEnum.ATTACK, StatEnum.SPECIAL_ATTACK]
    assert list(move.self_stages[:2]) == [-1, -1]
