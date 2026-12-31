"""Immediate external dance execution from the normal battle scheduler."""
import jax
import jax.numpy as jnp
import pytest

from ninjax.battle.environment import Battle
from ninjax.battle.types import ActionType, BattleAction
from ninjax.enums.abilities import AbilityEnum as A
from ninjax.enums.pokemon import StatEnum, Status, Type
from ninjax.side.electric_charge import set_electric_charge
from ninjax.side.updates import update_active_fields
from unit_tests.battle.test_battle import neutral_type
from unit_tests.reference.test_curated_moves import equip_move


@pytest.mark.parametrize('player', [0, 1])
def test_dancer_copies_without_a_move_slot_or_pp(neutral_type, player):
    """A successful dance is copied even if the dancer does not know the move."""
    key, state = neutral_type
    state = equip_move(state, 'Dragon Dance', player)
    state = equip_move(state, 'Calm Mind', 1-player)
    state = update_active_fields(state, 1-player, ability=jnp.array([A.DANCER]))
    with jax.disable_jit():
        env = Battle(state.team)
        episode, _ = env.reset(key)
        original = episode.battle.active_moves(1-player, 0)
        actions = BattleAction(jnp.zeros(2, jnp.int32), jnp.full(2, ActionType.ATTACK))
        out, _ = env.step(episode, actions)
    assert out.battle.boosts.normal_boosts[player, StatEnum.ATTACK] == 1
    assert out.battle.boosts.normal_boosts[1-player, StatEnum.ATTACK] == 1
    restored = out.battle.active_moves(1-player, 0)
    assert restored.identifier[0] == original.identifier[0]
    # The dancer's separately selected Calm Mind pays its ordinary PP.
    assert restored.current_pp[0] == original.current_pp[0] - 1
    assert out.battle.known_abilities[1-player, 0] == A.DANCER


def test_copied_petal_dance_does_not_start_a_lock(neutral_type):
    """The original user repeats Petal Dance while its Dancer copy is free."""
    key, state = neutral_type
    state = equip_move(state, 'Petal Dance', 0)
    state = equip_move(state, 'Calm Mind', 1)
    state = update_active_fields(state, 1, ability=jnp.array([A.DANCER]))
    with jax.disable_jit():
        env = Battle(state.team)
        episode, _ = env.reset(key)
        actions = BattleAction(jnp.zeros(2, jnp.int32), jnp.full(2, ActionType.ATTACK))
        out, _ = env.step(episode, actions)
    lock = out.battle.volatile_status.continuation.locked
    assert lock.move_id[0, 0] == 80
    assert lock.move_id[1, 0] == 0


def test_two_dancers_copy_only_once(neutral_type):
    """The external copy cannot start another Dancer reaction."""
    key, state = neutral_type
    state = equip_move(state, 'Dragon Dance', 0)
    state = equip_move(state, 'Calm Mind', 1)
    for player in (0, 1):
        state = update_active_fields(state, player, ability=jnp.array([A.DANCER]))
    with jax.disable_jit():
        env = Battle(state.team)
        episode, _ = env.reset(key)
        actions = BattleAction(jnp.zeros(2, jnp.int32), jnp.full(2, ActionType.ATTACK))
        out, _ = env.step(episode, actions)
    assert jnp.array_equal(out.battle.boosts.normal_boosts[:, StatEnum.ATTACK], jnp.array([1, 1]))


def test_copied_electric_dance_consumes_charge(neutral_type):
    """Revelation Dance uses the dancer's own type and consumes its Charge."""
    key, state = neutral_type
    state = equip_move(state, 'Revelation Dance', 0)
    state = equip_move(state, 'Calm Mind', 1)
    state = update_active_fields(state, 0, type_list=jnp.array([Type.NORMAL, Type.NONE]))
    state = update_active_fields(state, 1, ability=jnp.array([A.DANCER]),
                                 type_list=jnp.array([Type.ELECTRIC, Type.NONE]))
    with jax.disable_jit():
        env = Battle(state.team)
        episode, _ = env.reset(key)
        episode = episode.store_battle(set_electric_charge(episode.battle_with_writer(), 1))
        actions = BattleAction(jnp.zeros(2, jnp.int32), jnp.full(2, ActionType.ATTACK))
        out, _ = env.step(episode, actions)
    assert not out.battle.volatile_status.electric_charge[1, 0]
    assert out.battle.active_field('current_hp', 0)[0] < episode.battle.active_field('current_hp', 0)[0]


def test_failed_dance_does_not_trigger_dancer(neutral_type):
    """A dance that cannot raise either capped stat has no follow-up copy."""
    key, state = neutral_type
    state = equip_move(state, 'Dragon Dance', 0)
    state = equip_move(state, 'Calm Mind', 1)
    state = update_active_fields(state, 1, ability=jnp.array([A.DANCER]))
    with jax.disable_jit():
        env = Battle(state.team)
        episode, _ = env.reset(key)
        boosts = episode.battle.boosts
        stages = boosts.normal_boosts.at[0, StatEnum.ATTACK].set(6).at[0, StatEnum.SPEED].set(6)
        episode = episode.replace(battle=episode.battle.replace(boosts=boosts.replace(normal_boosts=stages)))
        actions = BattleAction(jnp.zeros(2, jnp.int32), jnp.full(2, ActionType.ATTACK))
        out, _ = env.step(episode, actions)
    assert out.battle.boosts.normal_boosts[1, StatEnum.ATTACK] == 0
    assert out.battle.known_abilities[1, 0] == -1


def test_sleep_interrupts_external_dance(neutral_type):
    """Dancer announces the copy before the holder's normal sleep check."""
    key, state = neutral_type
    state = equip_move(state, 'Dragon Dance', 0)
    state = equip_move(state, 'Calm Mind', 1)
    state = update_active_fields(state, 1, ability=jnp.array([A.DANCER]),
                                 status=jnp.array([Status.SLEEP]), sleep_counter=jnp.array([3]))
    with jax.disable_jit():
        env = Battle(state.team)
        episode, _ = env.reset(key)
        actions = BattleAction(jnp.zeros(2, jnp.int32), jnp.full(2, ActionType.ATTACK))
        out, _ = env.step(episode, actions)
    assert out.battle.boosts.normal_boosts[1, StatEnum.ATTACK] == 0
    assert out.battle.known_abilities[1, 0] == A.DANCER
