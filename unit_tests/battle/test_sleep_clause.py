"""Sleep Clause mode and sleep source tracking across party slots."""
import jax
import jax.numpy as jnp
import pytest

from ninjax.battle.environment import Battle
from ninjax.battle.types import BattleParams
from ninjax.enums.pokemon import Status
from ninjax.moves.status import _direct_status_move_rest
from ninjax.records.events import Cause
from ninjax.side.residual_conditions import tick_yawn
from ninjax.side.status_effects import set_status
from ninjax.side.updates import update_active_fields
from unit_tests.battle.test_battle import neutral_type
from unit_tests.reference.test_curated_moves import equip_move


inflict_sleep = jax.jit(set_status, static_argnames=('cause',))


def _switch_slot(state, player, slot):
    """Select another party slot while preserving its stored status."""
    return state.replace(active_index=state.active_index.at[player, 0].set(slot))


@pytest.mark.parametrize('enabled', [False, True])
def test_sleep_clause_configuration_reaches_reset(neutral_type, enabled):
    """A new public episode carries the selected sleep rule into battle state."""
    key, battle = neutral_type
    env = Battle(battle.team, BattleParams(sleep_clause=enabled))
    episode, _ = env.reset(key)
    assert bool(episode.battle.sleep_clause) == enabled
    assert not bool(BattleParams().sleep_clause)


@pytest.mark.parametrize('enabled', [False, True])
def test_sleep_clause_through_public_step(neutral_type, enabled):
    """Select Spore normally and apply the selected rule at hit time."""
    key, state = neutral_type
    team = equip_move(state, 'Spore').team
    team = team.replace(status=team.status.at[1, 1, 0].set(Status.SLEEP),
                        sleep_counter=team.sleep_counter.at[1, 1, 0].set(3))
    env = Battle(team, BattleParams(sleep_clause=enabled))
    with jax.disable_jit():
        episode, initial = env.reset(key)
        assert initial.extras['legal_action_mask'][0, 0]
        episode, result = env.step(episode, jnp.array([0, 0]))
    assert not result.extras['invalid_action']
    assert episode.battle.team.status[1, 1, 0] == Status.SLEEP
    assert episode.battle.team.status[1, 0, 0] == (Status.NONE if enabled else Status.SLEEP)


@pytest.mark.parametrize('target', [0, 1])
@pytest.mark.parametrize('enabled', [False, True])
def test_opposing_sleep_across_party_slots(neutral_type, target, enabled):
    """An opponent's living sleeping reserve occupies the clause in either orientation."""
    key, state = neutral_type
    state = state.replace(sleep_clause=jnp.bool_(enabled))
    key, state = inflict_sleep(key, state, target, jnp.array([Status.SLEEP]), source=1-target, cause=Cause.MOVE)
    state = _switch_slot(state, target, 1)
    _, state = inflict_sleep(key, state, target, jnp.array([Status.SLEEP]), source=1-target, cause=Cause.MOVE)
    assert state.team.status[target, 0, 0] == Status.SLEEP
    assert state.team.status[target, 1, 0] == (Status.NONE if enabled else Status.SLEEP)


@pytest.mark.parametrize('first_source', ['self', 'opponent', 'absent'])
def test_existing_sleep_source_is_preserved_with_its_slot(neutral_type, first_source):
    """Self sleep is ignored, while opposing and unowned sleep occupy the clause."""
    key, state = neutral_type
    state = state.replace(sleep_clause=jnp.bool_(True))
    source = {'self': 1, 'opponent': 0, 'absent': -1}[first_source]
    key, state = inflict_sleep(key, state, 1, jnp.array([Status.SLEEP]), source=source, cause=Cause.MOVE)
    state = _switch_slot(state, 1, 1)
    _, state = inflict_sleep(key, state, 1, jnp.array([Status.SLEEP]), source=0, cause=Cause.MOVE)
    assert state.team.status[1, 0, 0] == Status.SLEEP
    assert state.team.status[1, 1, 0] == (Status.SLEEP if first_source == 'self' else Status.NONE)


@pytest.mark.parametrize('release', ['cure', 'faint'])
def test_cured_or_fainted_sleep_releases_clause(neutral_type, release):
    """Only a living party member with current opposing sleep blocks another sleep."""
    key, state = neutral_type
    state = state.replace(sleep_clause=jnp.bool_(True))
    key, state = inflict_sleep(key, state, 1, jnp.array([Status.SLEEP]), source=0, cause=Cause.MOVE)
    if release == 'cure':
        state = update_active_fields(state, 1, status=jnp.array([Status.NONE]), sleep_counter=jnp.array([0]))
    else:
        state = update_active_fields(state, 1, current_hp=jnp.array([0]))
    state = _switch_slot(state, 1, 1)
    _, state = inflict_sleep(key, state, 1, jnp.array([Status.SLEEP]), source=0, cause=Cause.MOVE)
    assert state.team.status[1, 1, 0] == Status.SLEEP


def test_rest_succeeds_while_ally_has_opponent_sleep(neutral_type):
    """Rest remains self sleep when the opposing side already occupied the clause."""
    key, state = neutral_type
    state = state.replace(sleep_clause=jnp.bool_(True))
    key, state = inflict_sleep(key, state, 1, jnp.array([Status.SLEEP]), source=0, cause=Cause.MOVE)
    state = _switch_slot(state, 1, 1)
    hp = state.active_stats(1)[0]
    state = update_active_fields(state, 1, current_hp=jnp.array([hp // 2]))
    key, state = _direct_status_move_rest((key, state), player=1)
    assert state.active_field('status', 1)[0] == Status.SLEEP
    assert state.active_field('current_hp', 1)[0] == hp
    state = _switch_slot(state, 1, 2)
    _, state = inflict_sleep(key, state, 1, jnp.array([Status.SLEEP]), source=0, cause=Cause.MOVE)
    assert state.active_field('status', 1)[0] == Status.NONE


@pytest.mark.parametrize('enabled', [False, True])
def test_yawn_expiry_obeys_sleep_clause(neutral_type, enabled):
    """Delayed sleep observes a reserve's status when the drowsiness expires."""
    key, state = neutral_type
    state = state.replace(sleep_clause=jnp.bool_(enabled))
    key, state = inflict_sleep(key, state, 1, jnp.array([Status.SLEEP]), source=0, cause=Cause.MOVE)
    state = _switch_slot(state, 1, 1)
    residuals = state.volatile_status.residuals
    residuals = residuals.replace(yawn_turns=residuals.yawn_turns.at[1, 0].set(1))
    state = state.replace(volatile_status=state.volatile_status.replace(residuals=residuals))
    _, state = tick_yawn(key, state, jnp.array([0, 1]))
    assert state.active_field('status', 1)[0] == (Status.NONE if enabled else Status.SLEEP)
    assert state.volatile_status.residuals.yawn_turns[1, 0] == 0


def test_sleep_source_replaced_after_cure_and_reapplication(neutral_type):
    """New opposing sleep supersedes a prior self-inflicted sleep on the same slot."""
    key, state = neutral_type
    state = state.replace(sleep_clause=jnp.bool_(True))
    key, state = inflict_sleep(key, state, 1, jnp.array([Status.SLEEP]), source=1, cause=Cause.MOVE)
    state = update_active_fields(state, 1, status=jnp.array([Status.NONE]), sleep_counter=jnp.array([0]))
    key, state = inflict_sleep(key, state, 1, jnp.array([Status.SLEEP]), source=0, cause=Cause.MOVE)
    state = _switch_slot(state, 1, 1)
    _, state = inflict_sleep(key, state, 1, jnp.array([Status.SLEEP]), source=0, cause=Cause.MOVE)
    assert state.team.status[1, 0, 0] == Status.SLEEP
    assert state.team.status[1, 1, 0] == Status.NONE


def test_preexisting_sleep_with_unknown_source_counts(neutral_type):
    """A caller-provided sleeping party member has unowned sleep by default."""
    key, state = neutral_type
    state = state.replace(sleep_clause=jnp.bool_(True))
    state = update_active_fields(state, 1, status=jnp.array([Status.SLEEP]), sleep_counter=jnp.array([2]))
    state = _switch_slot(state, 1, 1)
    _, state = inflict_sleep(key, state, 1, jnp.array([Status.SLEEP]), source=0, cause=Cause.MOVE)
    assert state.team.status[1, 1, 0] == Status.NONE
