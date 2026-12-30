"""Charge's shared volatile, hit activation and move lifecycle."""
import jax
import jax.numpy as jnp
import pytest

from ninjax.calculations.damage import compute_base_power
from ninjax.battle.switching import reset_switch_effects
from ninjax.enums.abilities import AbilityEnum as A
from ninjax.enums.pokemon import StatEnum
from ninjax.moves.effects import after_every_hit
from ninjax.moves.execution import move_interrupted
from ninjax.moves.status import _generic_status_move
from ninjax.side.electric_charge import consume_electric_charge, set_electric_charge
from ninjax.side.updates import clear_volatile_status, update_active_fields
from ninjax.teams.construction import make_move
from unit_tests.battle.test_battle import neutral_type


@pytest.mark.parametrize('defender', [0, 1])
def test_electromorphosis_restarts_on_noncontact_hit(neutral_type, defender):
    """A living holder acquires Charge from a damaging hit and can refresh it."""
    key, state = neutral_type
    state = update_active_fields(state, defender, ability=jnp.array([A.ELECTROMORPHOSIS]))
    hit = jax.jit(after_every_hit)
    move = make_move('Earthquake')
    for _ in range(2):
        key, state = hit(key, state, jnp.int32(1 - defender), move, jnp.bool_(False), 10, 10)
        assert state.volatile_status.electric_charge[defender, 0]
        assert state.known_abilities[defender, 0] == A.ELECTROMORPHOSIS
    state = clear_volatile_status(state, defender)
    assert not state.volatile_status.electric_charge[defender, 0]


def test_charge_move_and_capped_defense(neutral_type):
    """Charge always establishes its volatile, including at maximum Special Defense."""
    key, state = neutral_type
    boosts = state.boosts.normal_boosts.at[0, StatEnum.SPECIAL_DEFENSE].set(6)
    state = state.replace(boosts=state.boosts.replace(normal_boosts=boosts))
    move = make_move('Charge')
    assert move.implemented[0]
    _, state = jax.jit(_generic_status_move)(key, state, jnp.int32(0), move, 0, 0)
    assert state.volatile_status.electric_charge[0, 0]
    assert state.boosts.normal_boosts[0, StatEnum.SPECIAL_DEFENSE] == 6
    assert consume_electric_charge(state, 0, move).volatile_status.electric_charge[0, 0]


@pytest.mark.parametrize('transfer,expected', [(0, False), (1, True), (2, False)])
def test_charge_passes_only_with_baton_pass(neutral_type, transfer, expected):
    """Baton Pass retains Charge while ordinary switches and Shed Tail clear it."""
    _, state = neutral_type
    state = set_electric_charge(state, 0)
    state = reset_switch_effects(state, 0, transfer=transfer)
    assert bool(state.volatile_status.electric_charge[0, 0]) == expected


@pytest.mark.parametrize('move_name', ['Thunderbolt', 'Tackle'])
def test_charge_only_doubles_electric_power(neutral_type, move_name):
    """The BasePower modifier applies to Electric moves before damage calculation."""
    _, state = neutral_type
    move = make_move(move_name)
    attacker, defender = state.active[0], state.active[1]
    base = compute_base_power(attacker, defender, move, state.terrain)
    charged = compute_base_power(attacker, defender, move, state.terrain, electric_charge=True)
    assert jnp.array_equal(charged, base * (2 if move_name == 'Thunderbolt' else 1))


@pytest.mark.parametrize('move_name,struggle,remains', [
    ('Thunderbolt', False, False),
    ('Tackle', False, True),
    ('Thunderbolt', True, True),
    ('Charge', False, True),
])
def test_charge_consumption_on_aborted_move(neutral_type, move_name, struggle, remains):
    """An aborted Electric attempt consumes Charge, with Struggle and Charge exempt."""
    key, state = neutral_type
    state = set_electric_charge(state, 0)
    _, state = move_interrupted(key, state, 0, 0, move=make_move(move_name), struggle=struggle)
    assert bool(state.volatile_status.electric_charge[0, 0]) == remains
