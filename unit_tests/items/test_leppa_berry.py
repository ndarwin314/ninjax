"""Leppa Berry restoration, suppression and called-move slot handling."""
import jax
import jax.numpy as jnp
import pytest

from ninjax.enums.abilities import AbilityEnum as A
from ninjax.enums.items import ItemEnum as I
from ninjax.enums.pokemon import Status
from ninjax.moves.execution import _install_called_move, _restore_copycat
from ninjax.side.item_effects import apply_eaten_berry, apply_flung_item, eat_opposing_berry, is_berry, leppa_berry, run_berry_abilities, status_berry, update_items
from ninjax.side.updates import update_active_fields
from ninjax.teams.construction import make_move
from unit_tests.battle.test_battle import neutral_type
from unit_tests.reference.test_curated_moves import equip_move


update = jax.jit(update_items)
eat = jax.jit(apply_eaten_berry)


def set_pp(state, player, index, current, maximum):
    """Set one active move slot's current and maximum PP."""
    bank = state.team.moves
    slot = state.active_index[player, 0]
    bank = bank.replace(current_pp=bank.current_pp.at[player, slot, index, 0].set(current),
                        max_pp=bank.max_pp.at[player, slot, index, 0].set(maximum))
    return state.replace(team=state.team.replace(moves=bank))


@pytest.mark.parametrize('player', [0, 1])
def test_leppa_uses_first_empty_move_and_ignores_padding(neutral_type, player):
    """An active depleted slot is restored, while unused zero slots are ignored."""
    _, state = neutral_type
    state = equip_move(state, 'Tackle', player)
    state = update_active_fields(state, player, item=jnp.array([I.LEPPA_BERRY]))
    assert update(state).active_field('item', player)[0] == I.LEPPA_BERRY
    state = set_pp(state, player, 0, 0, 20)
    out = update(state)
    assert out.active_move_field('current_pp', player)[0, 0] == 10
    assert out.active_field('item', player)[0] == I.NONE
    assert out.consumed_items[player, 0] == I.LEPPA_BERRY
    assert out.ate_berry[player, 0]
    assert is_berry(I.LEPPA_BERRY)


@pytest.mark.parametrize('ability,magic_room,foe,expected', [
    (A.NONE, 0, A.NONE, True), (A.KLUTZ, 0, A.NONE, False),
    (A.NONE, 3, A.NONE, False), (A.NONE, 0, A.UNNERVE, False),
])
def test_leppa_obeys_suppression(neutral_type, ability, magic_room, foe, expected):
    """Item suppression and a living opposing Unnerve holder prevent eating."""
    _, state = neutral_type
    state = equip_move(state, 'Tackle')
    state = set_pp(state, 0, 0, 0, 5)
    state = update_active_fields(state, 0, ability=jnp.array([ability]), item=jnp.array([I.LEPPA_BERRY]))
    state = update_active_fields(state, 1, ability=jnp.array([foe]))
    state = state.replace(magic_room_duration=jnp.int32(magic_room))
    out = update(state)
    assert out.active_move_field('current_pp', 0)[0, 0] == (5 if expected else 0)
    assert (out.active_field('item', 0)[0] == I.NONE) == expected


@pytest.mark.parametrize('ability,expected', [(A.NONE, 11), (A.RIPEN, 21)])
def test_force_eaten_leppa_falls_back_to_first_depleted(neutral_type, ability, expected):
    """Forced eating restores a depleted slot even without a zero-PP move."""
    _, state = neutral_type
    state = equip_move(state, 'Tackle')
    state = set_pp(state, 0, 0, 1, 30)
    state = update_active_fields(state, 0, ability=jnp.array([ability]))
    out = eat(state, jnp.int32(0), jnp.int32(I.LEPPA_BERRY))
    assert out.active_move_field('current_pp', 0)[0, 0] == expected


def test_zero_pp_takes_precedence_over_earlier_depleted_slot(neutral_type):
    """Forced eating chooses a zero-PP slot before a partially used slot."""
    _, state = neutral_type
    state = equip_move(state, 'Tackle')
    bank = state.team.moves
    move = make_move('Recover')
    bank = jax.tree.map(lambda field, value: field.at[0, 0, 1].set(value), bank, move)
    state = state.replace(team=state.team.replace(moves=bank))
    state = set_pp(state, 0, 0, 4, 20)
    state = set_pp(state, 0, 1, 0, 16)
    out = eat(state, jnp.int32(0), jnp.int32(I.LEPPA_BERRY))
    assert list(out.active_move_field('current_pp', 0)[:2, 0]) == [4, 10]


def test_bug_bite_eating_counts_for_belch_without_cud_chew(neutral_type):
    """Eating the opponent's berry marks the eater without scheduling replay."""
    _, state = neutral_type
    state = update_active_fields(state, 0, ability=jnp.array([A.CUD_CHEW]))
    state = update_active_fields(state, 1, item=jnp.array([I.LEPPA_BERRY]))
    state = eat_opposing_berry(state, 0, 1)
    assert state.ate_berry[0, 0]
    assert state.volatile_status.ability_state.cud_chew_item[0, 0] == I.NONE


def test_fling_marks_berry_eaten_even_when_klutz_suppresses_effect(neutral_type):
    """Klutz blocks the thrown berry's payload but the eater can use Belch."""
    _, state = neutral_type
    state = update_active_fields(state, 1, ability=jnp.array([A.KLUTZ]))
    state = apply_flung_item(state, 1, I.LEPPA_BERRY)
    assert state.ate_berry[1, 0]


def test_embargo_blocks_flung_berry_but_cud_chew_remembers_it(neutral_type):
    """A suppressed Fling payload still dispatches the eater's EatItem event."""
    _, state = neutral_type
    state = update_active_fields(state, 1, ability=jnp.array([A.CUD_CHEW]), status=jnp.array([Status.BURN]))
    v = state.volatile_status
    state = state.replace(volatile_status=v.replace(embargo_turns=v.embargo_turns.at[1, 0].set(3)))
    state = apply_flung_item(state, 1, I.LUM_BERRY)
    assert state.active_field('status', 1)[0] == Status.BURN
    assert state.volatile_status.ability_state.cud_chew_item[1, 0] == I.LUM_BERRY


def test_magic_room_suppresses_cud_chew_replayed_payload(neutral_type):
    """The replay announces its activation while Magic Room blocks its berry effect."""
    key, state = neutral_type
    state = update_active_fields(state, 0, ability=jnp.array([A.CUD_CHEW]), item=jnp.array([I.LUM_BERRY]),
                                 status=jnp.array([Status.BURN]))
    state = status_berry(state, 0)
    key, state = run_berry_abilities(key, state, jnp.arange(2))
    state = update_active_fields(state, 0, status=jnp.array([Status.POISON]))
    state = state.replace(magic_room_duration=jnp.int32(3))
    _, state = run_berry_abilities(key, state, jnp.arange(2))
    assert state.active_field('status', 0)[0] == Status.POISON
    assert state.volatile_status.ability_state.cud_chew_item[0, 0] == I.NONE


@pytest.mark.parametrize('forced', [False, True])
def test_called_move_restores_pp_to_original_caller(neutral_type, forced):
    """A temporary Copycat payload leaves Leppa's restoration on the caller slot."""
    _, state = neutral_type
    state = equip_move(state, 'Copycat')
    state = set_pp(state, 0, 0, 0, 20)
    state = update_active_fields(state, 0, item=jnp.array([I.LEPPA_BERRY]))
    v = state.volatile_status
    state = state.replace(volatile_status=v.replace(move_history=v.move_history.replace(
        last_move_id=v.move_history.last_move_id.at[0, 0].set(383))))
    original = state.active_moves(0, 0)
    called = make_move('Tackle')
    state = _install_called_move(state, player=0, index=0, called=called, continued=False)
    state = eat(state, jnp.int32(0), jnp.int32(I.LEPPA_BERRY)) if forced else leppa_berry(state, 0)
    state = _restore_copycat(state, player=0, slot=0, index=0, original=original,
                             identifier=called.identifier[0], old_move=jnp.int32(383))
    assert state.active_move_field('identifier', 0)[0, 0] == 383
    assert state.active_move_field('current_pp', 0)[0, 0] == 10
    assert state.volatile_status.called_move.temporary_slot[0, 0] == -1
