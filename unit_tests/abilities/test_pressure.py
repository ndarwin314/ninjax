"""Pressure PP accounting at move selection and called-move boundaries."""
import jax
import jax.numpy as jnp
import pytest

from ninjax.battle.actions import step_move
from ninjax.battle.environment import Battle
from ninjax.enums.abilities import AbilityEnum as A
from ninjax.enums.items import ItemEnum as I
from ninjax.enums.pokemon import Status
from ninjax.moves.execution import _charge_pressure
from ninjax.side.property_effects import _pack_bank
from ninjax.side.updates import update_active, update_active_fields
from ninjax.teams.construction import make_move
from unit_tests.battle.test_battle import neutral_type
from unit_tests.reference.test_curated_moves import equip_move


@pytest.mark.parametrize('name,expected', [
    ('Tackle', True), ('Stealth Rock', True), ('Spikes', True),
    ('Rain Dance', True), ('Perish Song', True), ('Recover', False), ('Swords Dance', False),
])
def test_pressure_target_policy(name, expected):
    """Field and hazard metadata retain their native Pressure target policy."""
    assert bool(make_move(name).pressure_target[0]) == expected


@pytest.mark.parametrize('player', [0, 1])
@pytest.mark.parametrize('pp,expected', [(1, 0), (2, 1)])
def test_pressure_extra_pp_is_clamped_and_symmetric(neutral_type, player, pp, expected):
    """The extra deduction uses the actor's party slot and never becomes negative."""
    _, state = neutral_type
    state = update_active_fields(state, 1-player, ability=jnp.array([A.PRESSURE]))
    moves = state.team.moves
    state = state.replace(team=state.team.replace(moves=moves.replace(
        current_pp=moves.current_pp.at[player, 0, 0, 0].set(pp))))
    result = jax.jit(_charge_pressure)(state, jnp.int32(player), jnp.int32(0), make_move('Tackle'), True)
    assert result.active_moves(player, 0).current_pp[0] == expected


def test_pressure_sleep_talk_charges_caller(neutral_type):
    """A called targeted move charges Sleep Talk and leaves the called slot alone."""
    key, state = neutral_type
    state = equip_move(state, 'Sleep Talk')
    mon = state.active[0]
    tackle = make_move('Tackle')
    bank = jax.tree.map(lambda values, move: values.at[1].set(move), mon.moves, tackle)
    bank = bank.replace(implemented=bank.implemented.at[2:, 0].set(False))
    state = update_active(state, 0, mon.replace(moves=bank, status=jnp.array([Status.SLEEP]),
                                                 sleep_counter=jnp.array([3])))
    state = update_active_fields(state, 1, ability=jnp.array([A.PRESSURE]))
    before = state.active_moves(0).current_pp[:, 0]
    with jax.disable_jit():
        _, out = step_move(key, state, 0, 0, False)
    after = out.active_moves(0).current_pp[:, 0]
    assert after[0] == before[0] - 2
    assert after[1] == before[1]


def test_pressure_copycat_restores_caller_pp(neutral_type):
    """A called move charges Copycat before its temporary move slot is restored."""
    key, state = neutral_type
    state = equip_move(state, 'Copycat')
    state = update_active_fields(state, 1, ability=jnp.array([A.PRESSURE]))
    state = state.replace(last_executed_move=_pack_bank(make_move('Tackle')))
    before = state.active_moves(0, 0).current_pp[0]
    with jax.disable_jit():
        _, out = step_move(key, state, 0, 0, False)
    assert out.active_moves(0, 0).identifier[0] == make_move('Copycat').identifier[0]
    assert out.active_moves(0, 0).current_pp[0] == before - 2


def test_pressure_leppa_restore_keeps_committed_move_public(neutral_type):
    """A net PP gain still reveals the announced move in a public battle."""
    key, state = neutral_type
    state = equip_move(equip_move(state, 'Tackle'), 'Calm Mind', 1)
    state = update_active_fields(state, 0, item=jnp.array([I.LEPPA_BERRY]))
    state = update_active_fields(state, 1, ability=jnp.array([A.PRESSURE]))
    moves = state.team.moves
    team = state.team.replace(moves=moves.replace(current_pp=moves.current_pp.at[0, 0, 0, 0].set(2)))
    with jax.disable_jit():
        env = Battle(team)
        initial, _ = env.reset(key)
        out, _ = env.step(initial, jnp.array([0, 0]))
    assert not initial.revealed_moves[0, 0, 0]
    assert out.battle.active_moves(0, 0).current_pp[0] == 10
    assert out.battle.active_field('item', 0)[0] == I.NONE
    assert out.revealed_moves[0, 0, 0]
    assert out.battle.public_move_ids[0, 0, 0] == make_move('Tackle').identifier[0]
