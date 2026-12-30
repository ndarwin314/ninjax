"""Attract and Cute Charm share a source-linked volatile condition."""
import jax
import jax.numpy as jnp
import pytest

from ninjax.ability_effects import update_ability_cures
from ninjax.battle.interruptions import before_move
from ninjax.enums.abilities import AbilityEnum as A
from ninjax.enums.items import ItemEnum as I
from ninjax.moves.status import _generic_status_move
from ninjax.records.events import Cause
from ninjax.side.faint_effects import direct_faint, resolve_faints
from ninjax.side.infatuation import apply_cute_charm, apply_infatuation
from ninjax.side.trapping import clear_source_linked
from ninjax.side.updates import update_active_fields
from ninjax.teams.construction import make_move
from unit_tests.battle.test_battle import neutral_type


def genders(state, source, source_gender, target_gender):
    """Set the active pair's projected gender IDs."""
    state = update_active_fields(state, source, gender=jnp.array([source_gender]))
    return update_active_fields(state, 1 - source, gender=jnp.array([target_gender]))


@pytest.mark.parametrize('source', [0, 1])
@pytest.mark.parametrize('source_gender,target_gender,expected', [
    (1, 2, True), (2, 1, True), (1, 1, False), (2, 2, False),
    (0, 1, False), (2, 0, False),
])
def test_gender_and_source_link(neutral_type, source, source_gender, target_gender, expected):
    """Only opposing male and female participants can become infatuated."""
    _, state = neutral_type
    target = 1 - source
    state = genders(state, source, source_gender, target_gender)
    state, applied = jax.jit(apply_infatuation)(state, target, source)
    assert bool(applied) == expected
    assert (state.volatile_status.infatuation_source_slot[target, 0] >= 0) == expected
    state = clear_source_linked(state, source)
    assert state.volatile_status.infatuation_source_slot[target, 0] == -1


@pytest.mark.parametrize('ability', [A.OBLIVIOUS, A.AROMA_VEIL])
def test_attract_blocked_by_effective_ability(neutral_type, ability):
    """Oblivious and Aroma Veil block infatuation at application."""
    _, state = neutral_type
    state = genders(state, 0, 1, 2)
    state = update_active_fields(state, 1, ability=jnp.array([ability]))
    state, applied = apply_infatuation(state, 1, 0)
    assert not applied and state.volatile_status.infatuation_source_slot[1, 0] == -1


def test_mental_herb_cures_infatuation_immediately(neutral_type):
    """The holder consumes Mental Herb after the volatile successfully starts."""
    _, state = neutral_type
    state = genders(state, 0, 1, 2)
    state = update_active_fields(state, 1, item=jnp.array([I.MENTAL_HERB]))
    state, applied = apply_infatuation(state, 1, 0)
    assert applied and state.active_field('item', 1)[0] == I.NONE
    assert state.volatile_status.infatuation_source_slot[1, 0] == -1


def test_oblivious_cures_existing_infatuation(neutral_type):
    """Acquiring Oblivious clears a previously installed attraction."""
    _, state = neutral_type
    state = genders(state, 0, 1, 2)
    state, applied = apply_infatuation(state, 1, 0)
    assert applied
    state = update_active_fields(state, 1, ability=jnp.array([A.OBLIVIOUS]))
    state = update_ability_cures(state)
    assert state.volatile_status.infatuation_source_slot[1, 0] == -1


def test_cute_charm_on_lethal_hit_clears_at_faint(neutral_type):
    """A fainted Cute Charm holder can trigger before its faint is resolved."""
    _, state = neutral_type
    state = genders(state, 0, 1, 2)
    state = update_active_fields(state, 1, ability=jnp.array([A.CUTE_CHARM]))
    state = direct_faint(state, 1, 0, Cause.MOVE)
    state, applied = apply_infatuation(state, 0, 1, ability=A.CUTE_CHARM)
    assert applied and state.volatile_status.infatuation_source_slot[0, 0] >= 0
    state = resolve_faints(state)
    assert state.volatile_status.infatuation_source_slot[0, 0] == -1


def test_attract_move_and_before_action_roll(neutral_type):
    """Attract installs the condition and the action check can stop a move."""
    key, state = neutral_type
    state = genders(state, 0, 1, 2)
    move = make_move('Attract')
    assert move.implemented[0]
    _, state = jax.jit(_generic_status_move)(key, state, jnp.int32(0), move, 0, 0)
    assert state.volatile_status.infatuation_source_slot[1, 0] == state.active_index[0, 0]
    keys = jax.random.split(key, 24)
    _, _, interrupted = jax.jit(jax.vmap(before_move, in_axes=(0, None, None)))(keys, state, 1)
    assert jnp.any(interrupted) and jnp.any(~interrupted)


@pytest.mark.parametrize('item', [I.PROTECTIVE_PADS, I.NONE])
def test_cute_charm_contact_and_pads(neutral_type, item):
    """Cute Charm can attract a contact attacker unless Pads prevent reactions."""
    key, state = neutral_type
    state = genders(state, 0, 1, 2)
    state = update_active_fields(state, 0, item=jnp.array([item]))
    state = update_active_fields(state, 1, ability=jnp.array([A.CUTE_CHARM]))
    keys = jax.random.split(key, 24)
    _, states = jax.jit(jax.vmap(apply_cute_charm, in_axes=(0, None, None)))(keys, state, 0)
    attracted = states.volatile_status.infatuation_source_slot[:, 0, 0] >= 0
    assert bool(jnp.any(attracted)) == (item == I.NONE)
