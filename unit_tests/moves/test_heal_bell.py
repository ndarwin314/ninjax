"""Heal Bell party cure and singles move-routing checks."""
import jax
import jax.numpy as jnp
import pytest

from ninjax.enums.abilities import AbilityEnum as A
from ninjax.enums.pokemon import Status
from ninjax.moves.execution import move_used
from ninjax.moves.heal_bell import heal_bell
from ninjax.records.events import Cause, EventKind
from ninjax.records.hits import HitOutcome
from ninjax.restrictions import move_blocked_at_execution
from ninjax.teams.construction import make_move
from unit_tests.battle.test_battle import neutral_type
from unit_tests.reference.test_curated_moves import equip_move


@pytest.mark.parametrize('player', [0, 1])
@pytest.mark.parametrize('user_ability', [A.SOUNDPROOF, A.GOOD_AS_GOLD])
def test_heal_bell_cures_live_participants_and_records_slots(neutral_type, player, user_ability):
    """Cure the user and benched allies while preserving fainted and unselected slots."""
    _, state = neutral_type
    status = jnp.array([Status.SLEEP, Status.TOXIC, Status.BURN, Status.SLEEP, Status.PARALYZE, Status.NONE])
    team = state.team.replace(
        status=state.team.status.at[player, :, 0].set(status),
        sleep_counter=state.team.sleep_counter.at[player, :, 0].set(jnp.array([3, 0, 0, 2, 0, 0])),
        ability=state.team.ability.at[player, :, 0].set(jnp.array([
            user_ability, A.SOUNDPROOF, A.GOOD_AS_GOLD, A.NONE, A.NONE, A.NONE])),
        current_hp=state.team.current_hp.at[player, 3, 0].set(0))
    state = state.replace(team=team, roster=state.roster.at[player, 4].set(False),
        toxic_counter=state.toxic_counter.at[player, 0].set(4),
        sleep_from_self=state.sleep_from_self.at[player, :].set(jnp.array([True, False, False, True, False, False])),
        event_context=state.event_context.replace(source=jnp.int32(player), cause=jnp.int32(Cause.MOVE),
                                                  move_id=jnp.int32(215)))
    out = jax.jit(heal_bell)(state, jnp.int32(player))
    assert list(out.team.status[player, :, 0]) == [Status.NONE, Status.NONE, Status.NONE,
                                                  Status.SLEEP, Status.PARALYZE, Status.NONE]
    assert list(out.team.sleep_counter[player, :, 0]) == [0, 0, 0, 2, 0, 0]
    assert list(out.sleep_from_self[player]) == [False, False, False, True, False, False]
    assert out.toxic_counter[player, 0] == 0
    events = out.events
    cures = events.valid & (events.kind == EventKind.STATUS)
    assert list(events.slot[cures]) == [0, 1, 2]
    assert list(events.before[cures]) == [Status.SLEEP, Status.TOXIC, Status.BURN]
    assert jnp.all(events.source[cures] == player)
    assert jnp.all(events.cause[cures] == Cause.MOVE)
    assert jnp.all(events.move[cures] == 215)
    assert jnp.array_equal(out.active_index, state.active_index)
    assert jnp.array_equal(out.illusion_slot, state.illusion_slot)


def test_heal_bell_fails_without_a_curable_status(neutral_type):
    """Healthy or fainted teammates do not turn the move into a success."""
    _, state = neutral_type
    state = state.replace(team=state.team.replace(
        status=state.team.status.at[0, 1, 0].set(Status.BURN),
        current_hp=state.team.current_hp.at[0, 1, 0].set(0)))
    out = jax.jit(heal_bell)(state, jnp.int32(0))
    assert out.hit_results[0].outcome == HitOutcome.FAILED
    assert out.team.status[0, 1, 0] == Status.BURN
    assert not jnp.any(out.events.valid & (out.events.kind == EventKind.STATUS))


def test_heal_bell_runs_through_move_execution(neutral_type):
    """The normal move path cures the bench even against a Soundproof foe."""
    key, state = neutral_type
    state = equip_move(state, 'Heal Bell')
    state = state.replace(team=state.team.replace(
        status=state.team.status.at[0, 1, 0].set(Status.BURN),
        ability=state.team.ability.at[1, 0, 0].set(A.SOUNDPROOF)))
    # Test the full dispatcher without compiling every move branch for this case.
    with jax.disable_jit():
        _, out = move_used(key, state, jnp.int32(0), jnp.int32(0))
    assert out.team.status[0, 1, 0] == Status.NONE
    assert out.team.moves.current_pp[0, 0, 0, 0] == state.team.moves.current_pp[0, 0, 0, 0] - 1


def test_throat_chop_blocks_heal_bell_as_a_sound_move(neutral_type):
    """Heal Bell participates in the ordinary sound-move restriction."""
    _, state = neutral_type
    volatile = state.volatile_status
    restrictions = volatile.restrictions.replace(
        throat_chop_turns=volatile.restrictions.throat_chop_turns.at[0, 0].set(2))
    state = state.replace(volatile_status=volatile.replace(restrictions=restrictions))
    assert move_blocked_at_execution(state, 0, make_move('Heal Bell'))
