"""Hit-time and move-completion cases for the final Random Battle moves."""
import jax
import jax.numpy as jnp
import pytest

from ninjax.battle.interruptions import before_move
from ninjax.enums.abilities import AbilityEnum as A
from ninjax.enums.items import ItemEnum as I
from ninjax.enums.pokemon import FormEnum, StatEnum, Status
from ninjax.moves.effects import secondary_effects
from ninjax.moves.finalization import finish_damaging_move
from ninjax.moves.hit_resolution import _roll_fickle_beam, resolve_damaging_hit
from ninjax.moves.properties import move_accuracy
from ninjax.moves.protection import breaks_protection
from ninjax.moves.routing import _property_move_failed, prepare_hit_move
from ninjax.records.hits import HitOutcome, HitRecipient, record_hit
from ninjax.teams.construction import FORM_IDS, make_move
from unit_tests.battle.test_battle import neutral_type


compiled_hit = jax.jit(resolve_damaging_hit)
compiled_finish = jax.jit(finish_damaging_move)


def _damage(key, state, move):
    """Get first-hit damage while sharing one compiled damage path."""
    _, _, damage, _ = compiled_hit(key, state, jnp.int32(0), move)
    return int(damage[0])


def test_fickle_beam_applies_both_power_outcomes(neutral_type):
    """The power roll advances the key and uses the selected BasePower factor."""
    _, state = neutral_type
    move = make_move('Fickle Beam')
    seen = set()
    for seed in range(16):
        key = jax.random.key(seed)
        damage_key, boost = _roll_fickle_beam(key)
        boosted = bool(boost)
        if boosted in seen:
            continue
        seen.add(boosted)
        control = move.replace(identifier=jnp.array([0]), base_power=move.base_power * (2 if boosted else 1))
        assert _damage(key, state, move) == _damage(damage_key, state, control)
        if len(seen) == 2:
            break
    assert seen == {False, True}


@pytest.mark.parametrize('pending,switched', [(True, False), (False, True), (False, False)])
def test_payback_checks_the_current_target_queue_and_entry(neutral_type, pending, switched):
    """Payback doubles after the incumbent has no pending action."""
    key, state = neutral_type
    volatile = state.volatile_status
    queued = volatile.queued_move.replace(
        pending_move=volatile.queued_move.pending_move.at[1, 0].set(pending),
        pending_actor_slot=volatile.queued_move.pending_actor_slot.at[1, 0].set(0))
    entry = volatile.entry_turn.at[1, 0].set(0 if switched else -1)
    state = state.replace(volatile_status=volatile.replace(queued_move=queued, entry_turn=entry))
    move = make_move('Payback')
    power = 50 if pending or switched else 100
    control = move.replace(identifier=jnp.array([0]), base_power=jnp.array([power]))
    assert _damage(key, state, move) == _damage(key, state, control)


def test_glaive_rush_lasts_until_the_next_move_attempt(neutral_type):
    """A landed hit sets vulnerability through subsequent attacks and into the next attempt."""
    key, state = neutral_type
    move = make_move('Glaive Rush')
    hit = record_hit(state, 0, 0, HitOutcome.HIT, HitRecipient.SUBSTITUTE, 10)
    result = compiled_finish(hit, jnp.int32(1), move, jnp.int32(10), state.active[0])
    incoming = make_move('Tackle').replace(accuracy=jnp.array([.2]))
    assert move_accuracy(result, 0, incoming)[0] == 1
    assert _damage(key, result, incoming) == 2 * _damage(key, state, incoming)
    _, result, interrupted = before_move(key, result, 1, restriction_blocked=True)
    assert interrupted
    assert move_accuracy(result, 0, incoming)[0] < 1


def test_hyperspace_fury_uses_effective_unbound_form(neutral_type):
    """Effective Hoopa-Unbound can use the guard-breaking, doll-bypassing move."""
    _, state = neutral_type
    move = make_move('Hyperspace Fury')
    assert _property_move_failed(state, 0, move)
    assert FORM_IDS['hoopaunbound'] == FormEnum.HOOPA_UNBOUND
    volatile = state.volatile_status
    props = volatile.properties.replace(form=volatile.properties.form.at[0, 0].set(FormEnum.HOOPA_UNBOUND))
    state = state.replace(volatile_status=volatile.replace(properties=props))
    assert not _property_move_failed(state, 0, move)
    assert breaks_protection(move) and move.bypass_substitute[0] and move.always_hit[0]


def test_alluring_voice_reads_raises_before_the_hit(neutral_type):
    """The hit's own Stamina activation counts only for subsequent attacks."""
    key, state = neutral_type
    state = state.replace(team=state.team.replace(
        ability=state.team.ability.at[1, 0, 0].set(A.STAMINA)))
    move = make_move('Alluring Voice')
    key, state, _, _ = compiled_hit(key, state, jnp.int32(0), move)
    assert state.boosts.normal_boosts[1, StatEnum.DEFENSE] == 1
    assert state.volatile_status.confusion_turns[1, 0] == 0
    _, state, _, _ = compiled_hit(key, state, jnp.int32(0), move)
    assert state.volatile_status.confusion_turns[1, 0] > 0


@pytest.mark.parametrize('ability,item,user', [(A.NONE, I.NONE, A.NONE), (A.SHIELD_DUST, I.NONE, A.NONE),
    (A.NONE, I.COVERT_CLOAK, A.NONE), (A.NONE, I.NONE, A.SHEER_FORCE)])
def test_sparkling_aria_cures_after_move_only_if_secondary_landed(neutral_type, ability, item, user):
    """The ordinary secondary gate runs before Sparkling Aria's deferred burn cure."""
    key, state = neutral_type
    team = state.team.replace(
        status=state.team.status.at[1, 0, 0].set(Status.BURN),
        ability=state.team.ability.at[0, 0, 0].set(user).at[1, 0, 0].set(ability),
        item=state.team.item.at[1, 0, 0].set(item))
    state = state.replace(team=team)
    key, move = prepare_hit_move(key, state, 0, make_move('Sparkling Aria'))
    key, result = secondary_effects(key, state, 0, move)
    assert result.active_field('status', 1)[0] == Status.BURN
    result = compiled_finish(result, jnp.int32(0), move, jnp.int32(0), state.active[1])
    cured = ability == A.NONE and item == I.NONE and user == A.NONE
    assert result.active_field('status', 1)[0] == (Status.NONE if cured else Status.BURN)
