"""Damaging-hit reactions for Toxic Chain and Cursed Body."""
import jax
import jax.numpy as jnp
import pytest

from ninjax.enums.abilities import AbilityEnum as A
from ninjax.enums.items import ItemEnum as I
from ninjax.enums.pokemon import Status
from ninjax.moves.effects import after_every_hit, secondary_effects
from ninjax.moves.hit_resolution import resolve_damaging_hit
from ninjax.restrictions import attempt_restriction
from ninjax.side.updates import update_active_fields
from ninjax.teams.construction import make_move
from unit_tests.battle.test_battle import neutral_type
from unit_tests.reference.test_curated_moves import equip_move


hit_reactions = jax.jit(after_every_hit)
resolve_hit = jax.jit(resolve_damaging_hit)
apply_secondaries = jax.jit(secondary_effects)


def successful_key(*, both=False):
    """Choose a key whose first reaction roll, and optionally second, succeed."""
    for seed in range(100):
        key = jax.random.key(seed)
        next_key, roll = jax.random.split(key)
        if float(jax.random.uniform(roll)) >= .3:
            continue
        if both and float(jax.random.uniform(jax.random.split(next_key)[1])) >= .3:
            continue
        return key
    raise AssertionError('No successful test key found')


def set_last_move(state, player, identifier):
    """Mark a move as the active Pokémon's most recent selected move."""
    volatile = state.volatile_status
    history = volatile.move_history.replace(
        last_move_id=volatile.move_history.last_move_id.at[player, 0].set(identifier))
    return state.replace(volatile_status=volatile.replace(move_history=history))


@pytest.mark.parametrize('attacker', [0, 1])
def test_toxic_chain_noncontact_and_shield_dust(neutral_type, attacker):
    """A non-contact hit can poison, and Shield Dust prevents the attempt."""
    _, state = neutral_type
    defender = 1 - attacker
    state = update_active_fields(state, attacker, ability=jnp.array([A.TOXIC_CHAIN]))
    for ability, expected in ((A.NONE, Status.TOXIC), (A.SHIELD_DUST, Status.NONE),
                              (A.IMMUNITY, Status.NONE)):
        candidate = update_active_fields(state, defender, ability=jnp.array([ability]))
        _, out = hit_reactions(successful_key(), candidate, jnp.int32(attacker), make_move('Earthquake'),
                               jnp.array([False]), 20, 20)
        assert out.active_field('status', defender)[0] == expected
        assert out.known_abilities[attacker, 0] == (A.TOXIC_CHAIN if expected else -1)


@pytest.mark.parametrize('magic_room', [0, 3])
def test_covert_cloak_blocks_toxic_chain_and_move_secondaries(neutral_type, magic_room):
    """A held Cloak blocks both effects unless item suppression is active."""
    _, state = neutral_type
    state = update_active_fields(state, 0, ability=jnp.array([A.TOXIC_CHAIN]))
    state = update_active_fields(state, 1, item=jnp.array([I.COVERT_CLOAK]))
    state = state.replace(magic_room_duration=jnp.int32(magic_room))
    _, out = hit_reactions(successful_key(), state, jnp.int32(0), make_move('Earthquake'),
                           jnp.array([False]), 20, 20)
    assert out.active_field('status', 1)[0] == (Status.TOXIC if magic_room else Status.NONE)
    move = make_move('Flamethrower')
    effects = move.secondaries.replace(probabilities=move.secondaries.probabilities.at[0].set(1.))
    _, out = apply_secondaries(successful_key(), state, jnp.int32(0), move.replace(secondaries=effects))
    assert out.active_field('status', 1)[0] == (Status.BURN if magic_room else Status.NONE)


@pytest.mark.parametrize('attacker', [0, 1])
@pytest.mark.parametrize('defender_hp', [1, 200])
def test_cursed_body_uses_selected_move_and_works_on_faint(neutral_type, attacker, defender_hp):
    """The recorded caller is disabled and the defender can faint on the hit."""
    _, state = neutral_type
    defender = 1 - attacker
    state = equip_move(state, 'Sleep Talk', attacker)
    state = set_last_move(state, attacker, 214)
    state = update_active_fields(state, defender, ability=jnp.array([A.CURSED_BODY]),
                                 current_hp=jnp.array([defender_hp]))
    if defender_hp == 1:
        state = update_active_fields(state, defender, current_hp=jnp.array([0]), is_alive=jnp.array([False]))
    _, out = hit_reactions(successful_key(), state, jnp.int32(attacker), make_move('Earthquake'),
                           jnp.array([False]), 20, 20)
    restrictions = out.volatile_status.restrictions
    assert restrictions.disabled_move_id[attacker, 0] == 214
    assert restrictions.disable_turns[attacker, 0] == 4
    assert out.known_abilities[defender, 0] == A.CURSED_BODY


@pytest.mark.parametrize('case', ['last_pp', 'no_history', 'already_disabled', 'aroma_veil', 'struggle', 'future'])
def test_cursed_body_respects_disable_and_move_eligibility(neutral_type, case):
    """Cursed Body observes the target's current PP, protection and move history."""
    _, state = neutral_type
    state = equip_move(state, 'Tackle')
    state = set_last_move(state, 0, 33)
    state = update_active_fields(state, 1, ability=jnp.array([A.CURSED_BODY]))
    if case == 'last_pp':
        bank = state.team.moves
        state = state.replace(team=state.team.replace(moves=bank.replace(
            current_pp=bank.current_pp.at[0, 0, 0, 0].set(0))))
    elif case == 'no_history':
        state = set_last_move(state, 0, 0)
    elif case == 'already_disabled':
        v = state.volatile_status
        state = state.replace(volatile_status=v.replace(restrictions=v.restrictions.replace(
            disabled_move_id=v.restrictions.disabled_move_id.at[0, 0].set(99),
            disable_turns=v.restrictions.disable_turns.at[0, 0].set(2))))
    elif case == 'aroma_veil':
        state = update_active_fields(state, 0, ability=jnp.array([A.AROMA_VEIL]))
    move = make_move('Future Sight' if case == 'future' else 'Tackle')
    if case == 'struggle':
        move = move.replace(identifier=jnp.array([165]))
    _, out = hit_reactions(successful_key(), state, jnp.int32(0), move, jnp.array([False]), 20, 20)
    assert out.volatile_status.restrictions.disabled_move_id[0, 0] == (99 if case == 'already_disabled' else 0)
    assert out.known_abilities[1, 0] == -1


def test_cursed_body_mental_herb_and_callback_order(neutral_type):
    """Mental Herb cures Disable before Toxic Chain applies its status."""
    _, state = neutral_type
    state = equip_move(state, 'Tackle')
    state = set_last_move(state, 0, 33)
    state = update_active_fields(state, 0, ability=jnp.array([A.TOXIC_CHAIN]), item=jnp.array([I.MENTAL_HERB]))
    state = update_active_fields(state, 1, ability=jnp.array([A.CURSED_BODY]))
    _, out = hit_reactions(successful_key(both=True), state, jnp.int32(0), make_move('Earthquake'),
                           jnp.array([False]), 20, 20)
    assert out.volatile_status.restrictions.disable_turns[0, 0] == 0
    assert out.active_field('item', 0)[0] == I.NONE
    assert out.active_field('status', 1)[0] == Status.TOXIC
    assert out.known_abilities[1, 0] == A.CURSED_BODY
    events = out.events
    disabled = jnp.argmax(events.valid & (events.kind == 7) & (events.detail == 50))
    status = jnp.argmax(events.valid & (events.kind == 2) & (events.after == Status.TOXIC))
    assert disabled < status


@pytest.mark.parametrize('pending,turns', [(False, 5), (True, 4)])
def test_cursed_body_external_execution_uses_longer_duration(neutral_type, pending, turns):
    """A move repeated by Instruct is not the user's ordinary current action."""
    _, state = neutral_type
    state = equip_move(state, 'Tackle')
    state = set_last_move(state, 0, 33)
    state = update_active_fields(state, 1, ability=jnp.array([A.CURSED_BODY]))
    v = state.volatile_status
    state = state.replace(volatile_status=v.replace(queued_move=v.queued_move.replace(
        external_execution=v.queued_move.external_execution.at[0, 0].set(True),
        pending_move=v.queued_move.pending_move.at[0, 0].set(pending))))
    _, out = hit_reactions(successful_key(), state, jnp.int32(0), make_move('Tackle'),
                           jnp.array([False]), 20, 20)
    assert out.volatile_status.restrictions.disable_turns[0, 0] == turns


def test_toxic_chain_and_cursed_body_skip_substitute(neutral_type):
    """A damaging hit absorbed by Substitute does not dispatch either ability."""
    _, state = neutral_type
    state = equip_move(state, 'Earthquake')
    state = set_last_move(state, 0, 89)
    state = update_active_fields(state, 0, ability=jnp.array([A.TOXIC_CHAIN]))
    state = update_active_fields(state, 1, ability=jnp.array([A.CURSED_BODY]))
    v = state.volatile_status
    state = state.replace(volatile_status=v.replace(substitute_hp=v.substitute_hp.at[1, 0].set(30)))
    _, out, _, _ = resolve_hit(successful_key(both=True), state, jnp.int32(0), make_move('Earthquake'))
    assert out.active_field('status', 1)[0] == Status.NONE
    assert out.volatile_status.restrictions.disable_turns[0, 0] == 0


def test_disable_move_retains_its_duration_and_herb_behavior(neutral_type):
    """The shared Disable application preserves the ordinary move path."""
    _, state = neutral_type
    state = equip_move(state, 'Recover', 1)
    state = set_last_move(state, 1, 105)
    state, failed = attempt_restriction(state, 0, make_move('Disable'))
    assert not failed
    assert state.volatile_status.restrictions.disabled_move_id[1, 0] == 105
    assert state.volatile_status.restrictions.disable_turns[1, 0] == 5
