"""Ability timing at the residual and pre-move boundaries."""
import jax
import jax.numpy as jnp
import pytest

from ninjax.ability_effects import start_ability, suppress_ability
from ninjax.battle.interruptions import before_move
from ninjax.battle.residuals import residual_abilities
from ninjax.enums.abilities import AbilityEnum as A
from ninjax.enums.field import WeatherEnum
from ninjax.enums.pokemon import StatEnum, Status
from ninjax.side.queries import stat_modifier
from ninjax.side.updates import update_active_fields
from unit_tests.battle.test_battle import neutral_type


@pytest.mark.parametrize('player', [0, 1])
def test_slow_start_five_active_residuals_and_suppression(neutral_type, player):
    """Attack and Speed are halved until five eligible residual checkpoints."""
    key, state = neutral_type
    state = update_active_fields(state, player, ability=jnp.array([A.SLOW_START]))
    state = start_ability(state, player, entering=True)
    assert state.volatile_status.ability_state.slow_start_turns[player, 0] == 5
    assert stat_modifier(state, player, StatEnum.ATTACK, WeatherEnum.NONE) == 2048
    assert stat_modifier(state, player, StatEnum.SPECIAL_ATTACK, WeatherEnum.NONE) == 4096
    raw_speed = state.active_stats(player)[StatEnum.SPEED]
    assert state.effective_speeds[player] == raw_speed // 2
    # A holder that switched in this turn does not tick before its first active turn.
    state = state.replace(volatile_status=state.volatile_status.replace(
        entry_turn=state.volatile_status.entry_turn.at[player, 0].set(state.turn_number)))
    key, state = residual_abilities(key, state, status_cures=False)
    assert state.volatile_status.ability_state.slow_start_turns[player, 0] == 5
    state = state.replace(turn_number=state.turn_number + 1)
    for remaining in (4, 3, 2, 1, 0):
        key, state = residual_abilities(key, state, status_cures=False)
        assert state.volatile_status.ability_state.slow_start_turns[player, 0] == remaining
    assert stat_modifier(state, player, StatEnum.ATTACK, WeatherEnum.NONE) == 4096
    assert state.effective_speeds[player] == raw_speed
    state = start_ability(state, player, entering=True)
    state, success = suppress_ability(state, player)
    assert success and state.volatile_status.ability_state.slow_start_turns[player, 0] == 0
    assert stat_modifier(state, player, StatEnum.ATTACK, WeatherEnum.NONE) == 4096


@pytest.mark.parametrize('player', [0, 1])
def test_truant_alternates_and_flinch_consumes_eligible_check(neutral_type, player):
    """A check that reaches Truant toggles before a later flinch can interrupt."""
    key, state = neutral_type
    state = update_active_fields(state, player, ability=jnp.array([A.TRUANT]))
    check = jax.jit(before_move)
    key, state, interrupted = check(key, state, player)
    assert not interrupted and state.volatile_status.ability_state.truant_loaf[player, 0]
    key, state, interrupted = check(key, state, player)
    assert interrupted and not state.volatile_status.ability_state.truant_loaf[player, 0]
    v = state.volatile_status
    state = state.replace(volatile_status=v.replace(flinched=v.flinched.at[player, 0].set(True)))
    key, state, interrupted = check(key, state, player)
    assert interrupted and state.volatile_status.ability_state.truant_loaf[player, 0]
    key, state, interrupted = check(key, state, player)
    assert interrupted and not state.volatile_status.ability_state.truant_loaf[player, 0]


def test_sleep_prevents_truant_check(neutral_type):
    """Sleep stops the check before the latch changes or an ability is revealed."""
    key, state = neutral_type
    state = update_active_fields(state, 0, ability=jnp.array([A.TRUANT]),
                                 status=jnp.array([Status.SLEEP]), sleep_counter=jnp.array([3]))
    v = state.volatile_status
    state = state.replace(volatile_status=v.replace(ability_state=v.ability_state.replace(
        truant_loaf=v.ability_state.truant_loaf.at[0, 0].set(True))))
    _, state, interrupted = jax.jit(before_move)(key, state, 0)
    assert interrupted and state.volatile_status.ability_state.truant_loaf[0, 0]
    assert state.known_abilities[0, 0] == -1


@pytest.mark.parametrize('pending,acted,expected', [(True, False, False), (False, False, True), (False, True, True)])
def test_truant_acquisition_uses_current_action_state(neutral_type, pending, acted, expected):
    """Acquisition accounts for an existing queued move and a completed action."""
    _, state = neutral_type
    state = update_active_fields(state, 0, ability=jnp.array([A.TRUANT]))
    v = state.volatile_status
    state = state.replace(turn_number=jnp.int32(4), volatile_status=v.replace(
        entry_turn=v.entry_turn.at[0, 0].set(1),
        queued_move=v.queued_move.replace(pending_move=v.queued_move.pending_move.at[0, 0].set(pending)),
        move_history=v.move_history.replace(move_result=v.move_history.move_result.at[0, 0].set(acted))))
    state = start_ability(state, 0)
    assert bool(state.volatile_status.ability_state.truant_loaf[0, 0]) == expected
