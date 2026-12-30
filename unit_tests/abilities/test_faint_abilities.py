"""Knockout and faint ability reactions at the faint-resolution boundary."""
import jax.numpy as jnp
import pytest

from ninjax.ability_effects import start_ability
from ninjax.enums.abilities import AbilityEnum as A
from ninjax.enums.pokemon import FormEnum, StatEnum
from ninjax.records.events import Cause, EventKind
from ninjax.side.faint_effects import direct_faint, resolve_faints
from ninjax.side.updates import update_active_fields
from ninjax.teams.construction import FORM_IDS
from unit_tests.battle.test_battle import neutral_type


@pytest.mark.parametrize('source', [0, 1])
@pytest.mark.parametrize('ability,stat', [
    (A.MOXIE, StatEnum.ATTACK),
    (A.CHILLING_NEIGH, StatEnum.ATTACK),
    (A.GRIM_NEIGH, StatEnum.SPECIAL_ATTACK),
    (A.AS_ONE_CHILLING, StatEnum.ATTACK),
    (A.AS_ONE_GRIM, StatEnum.SPECIAL_ATTACK),
])
def test_move_ko_awards_correct_stage(neutral_type, source, ability, stat):
    """A surviving original source gains the specified stage on an opposing move KO."""
    _, state = neutral_type
    state = update_active_fields(state, source, ability=jnp.array([ability]))
    state = direct_faint(state, 1 - source, source, Cause.MOVE)
    state = resolve_faints(state)
    assert state.boosts.normal_boosts[source, stat] == 1
    assert jnp.sum(state.boosts.normal_boosts[source]) == 1


@pytest.mark.parametrize('cause', [Cause.WEATHER, Cause.CONTACT, Cause.RECOIL])
def test_non_move_faint_does_not_award_ko_boost(neutral_type, cause):
    """Only a move effect awards the attacker's knockout boost."""
    _, state = neutral_type
    state = update_active_fields(state, 0, ability=jnp.array([A.GRIM_NEIGH]))
    state = resolve_faints(direct_faint(state, 1, 0, cause))
    assert state.boosts.normal_boosts[0, StatEnum.SPECIAL_ATTACK] == 0


def test_delayed_ko_requires_original_source_slot(neutral_type):
    """A replacement cannot claim a faint credited to the previous active slot."""
    _, state = neutral_type
    state = update_active_fields(state, 0, ability=jnp.array([A.MOXIE]))
    state = direct_faint(state, 1, 0, Cause.MOVE)
    state = state.replace(active_index=state.active_index.at[0, 0].set(1))
    state = update_active_fields(state, 0, ability=jnp.array([A.MOXIE]))
    state = resolve_faints(state)
    assert state.boosts.normal_boosts[0, StatEnum.ATTACK] == 0


@pytest.mark.parametrize('source', [0, 1])
def test_soul_heart_runs_before_terminal_check(neutral_type, source):
    """An opposing faint boosts Soul-Heart even when it ends the battle."""
    _, state = neutral_type
    target = 1 - source
    state = update_active_fields(state, source, ability=jnp.array([A.SOUL_HEART]))
    state = state.replace(roster=state.roster.at[target, 1:].set(False))
    state = resolve_faints(direct_faint(state, target, -1, Cause.WEATHER))
    assert state.boosts.normal_boosts[source, StatEnum.SPECIAL_ATTACK] == 1
    assert state.winner == source
    events = state.events
    boost = events.valid & (events.kind == EventKind.BOOST)
    assert jnp.any(boost & (events.target == source) & (events.source == source))


@pytest.mark.parametrize('ability', [A.AS_ONE_CHILLING, A.AS_ONE_GRIM])
def test_as_one_reveals_both_ability_effects_on_start(neutral_type, ability):
    """As One announces itself and its Unnerve component at entry."""
    _, state = neutral_type
    state = update_active_fields(state, 0, ability=jnp.array([ability]))
    state = start_ability(state, 0, entering=True)
    events = state.events
    abilities = events.valid & (events.kind == EventKind.ABILITY)
    assert list(events.detail[abilities]) == [ability, A.UNNERVE]
    assert state.known_abilities[0, 0] == ability


def test_battle_bond_once_per_party_slot(neutral_type):
    """Bond Greninja gains three stages only on its first qualifying KO."""
    _, state = neutral_type
    state = update_active_fields(state, 0, ability=jnp.array([A.BATTLE_BOND]),
                                 species=jnp.array([658]), form=jnp.array([FormEnum.GRENINJA_BOND]))
    state = resolve_faints(direct_faint(state, 1, 0, Cause.MOVE))
    assert jnp.array_equal(state.boosts.normal_boosts[0], jnp.array([0, 1, 0, 1, 0, 1]))
    assert state.battle_bond_used[0, 0]
    state = state.replace(active_index=state.active_index.at[1, 0].set(1))
    state = resolve_faints(direct_faint(state, 1, 0, Cause.MOVE))
    assert jnp.array_equal(state.boosts.normal_boosts[0], jnp.array([0, 1, 0, 1, 0, 1]))
    assert FORM_IDS['greninjabond'] == FormEnum.GRENINJA_BOND


@pytest.mark.parametrize('form,transformed,final', [
    (FormEnum.DEFAULT, False, False),
    (FormEnum.GRENINJA_BOND, True, False),
    (FormEnum.GRENINJA_BOND, False, True),
])
def test_battle_bond_requires_eligible_form_and_nonterminal_ko(neutral_type, form, transformed, final):
    """The form, Transform and final-KO conditions are independently enforced."""
    _, state = neutral_type
    state = update_active_fields(state, 0, ability=jnp.array([A.BATTLE_BOND]),
                                 species=jnp.array([658]), form=jnp.array([form]))
    v = state.volatile_status
    state = state.replace(volatile_status=v.replace(transformed=v.transformed.at[0, 0].set(transformed)))
    if final:
        state = state.replace(roster=state.roster.at[1, 1:].set(False))
    state = resolve_faints(direct_faint(state, 1, 0, Cause.MOVE))
    assert not state.battle_bond_used[0, 0]
    assert jnp.all(state.boosts.normal_boosts[0] == 0)
