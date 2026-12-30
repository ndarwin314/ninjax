"""Regression cases for status-triggered abilities and Toxic Debris."""
from dataclasses import replace

import jax
import jax.numpy as jnp
import pytest

from ninjax.battle.switching import swap_out
from ninjax.enums.abilities import AbilityEnum as A
from ninjax.enums.items import ItemEnum as I
from ninjax.enums.moves import ProtectionKind
from ninjax.enums.pokemon import StatEnum, Status, Type
from ninjax.moves.effects import secondary_effects
from ninjax.moves.hit_resolution import resolve_damaging_hit
from ninjax.moves.routing import _prepare_normal_hit
from ninjax.moves.status import _generic_status_move
from ninjax.records.events import Cause, EventKind
from ninjax.records.hits import HitOutcome
from ninjax.side.status_effects import set_status
from ninjax.side.updates import update_active_fields
from ninjax.teams.construction import make_move
from ninjax.teams.curated import load_sets, make_ability_pool
from unit_tests.battle.test_battle import neutral_type
from unit_tests.reference.test_curated_moves import equip_move


inflict = jax.jit(set_status, static_argnames=('cause',))
apply_status_move = jax.jit(_generic_status_move)
apply_secondaries = jax.jit(secondary_effects)
prepare_hit = jax.jit(_prepare_normal_hit)
damaging_hit = jax.jit(resolve_damaging_hit)


@pytest.mark.parametrize('status,expected', [
    (Status.BURN, Status.BURN), (Status.PARALYZE, Status.PARALYZE),
    (Status.POISON, Status.POISON), (Status.TOXIC, Status.TOXIC),
    (Status.SLEEP, Status.NONE), (Status.FREEZE, Status.NONE),
])
def test_synchronize_reflects_eligible_status(neutral_type, status, expected):
    """The reply keeps the status identity and reaches the original source."""
    key, state = neutral_type
    state = update_active_fields(state, 0, ability=jnp.array([A.SYNCHRONIZE]))
    _, out = inflict(key, state, 0, jnp.array([status]), source=1, cause=Cause.MOVE)
    assert out.active_field('status', 0)[0] == status
    assert out.active_field('status', 1)[0] == expected


def test_synchronize_replies_to_contact_status(neutral_type):
    """An ability-inflicted contact burn can trigger the non-move reply path."""
    key, state = neutral_type
    state = update_active_fields(state, 0, ability=jnp.array([A.SYNCHRONIZE]))
    state = update_active_fields(state, 1, ability=jnp.array([A.FLAME_BODY]))
    _, out = inflict(key, state, 0, jnp.array([Status.BURN]), source=1, cause=Cause.CONTACT)
    assert jnp.all(out.active.status == Status.BURN)
    assert out.known_abilities[0, 0] == A.SYNCHRONIZE


def test_two_synchronize_holders_reply_before_lum_berries(neutral_type):
    """The second callback announces once while the first holder is still statused."""
    key, state = neutral_type
    for player in (0, 1):
        state = update_active_fields(state, player, ability=jnp.array([A.SYNCHRONIZE]), item=jnp.array([I.LUM_BERRY]))
    _, out = apply_status_move(key, state, jnp.int32(0), make_move('Glare'), 0, 0)
    events = out.events
    mask = events.valid & ((events.kind == EventKind.STATUS) | (events.kind == EventKind.ABILITY) |
                           (events.kind == EventKind.ITEM))
    assert list(events.kind[mask]) == [
        EventKind.STATUS, EventKind.ABILITY, EventKind.STATUS, EventKind.ABILITY,
        EventKind.ITEM, EventKind.STATUS, EventKind.ITEM, EventKind.STATUS,
    ]
    assert list(events.target[mask]) == [1, 1, 0, 0, 0, 0, 1, 1]
    assert jnp.all(out.active.status == Status.NONE) and jnp.all(out.active.item == I.NONE)


@pytest.mark.parametrize('safeguard', [False, True])
def test_synchronize_respects_reply_immunities(neutral_type, safeguard):
    """The original source can be protected by its typing or its side's Safeguard."""
    key, state = neutral_type
    state = update_active_fields(state, 1, ability=jnp.array([A.SYNCHRONIZE]))
    if safeguard:
        state = state.replace(side_conditions=state.side_conditions.replace(
            safeguard=state.side_conditions.safeguard.at[0, 0].set(3)))
    else:
        state = update_active_fields(state, 0, type_list=jnp.array([Type.FIRE, Type.NONE]))
    _, out = inflict(key, state, 1, jnp.array([Status.BURN]), cause=Cause.MOVE, source=0)
    assert out.active_field('status', 0)[0] == Status.NONE
    assert out.active_field('status', 1)[0] == Status.BURN
    assert out.known_abilities[1, 0] == A.SYNCHRONIZE


def test_toxic_spikes_skip_synchronize(neutral_type):
    """A retained move context cannot turn a switch-in hazard into a reply."""
    key, state = neutral_type
    state = state.replace(event_context=state.event_context.replace(
        source=jnp.int32(0), cause=jnp.int32(Cause.MOVE), move_id=jnp.int32(92)),
        hazards=state.hazards.replace(toxic_spikes=state.hazards.toxic_spikes.at[1, 0].set(1)),
        team=state.team.replace(ability=state.team.ability.at[1, 1, 0].set(A.SYNCHRONIZE)))
    out = swap_out(key, state, 1, 1)
    assert out.active_field('status', 1)[0] == Status.POISON
    assert out.active_field('status', 0)[0] == Status.NONE
    assert out.known_abilities[1, 1] == -1


@pytest.mark.parametrize('species,ability,target_ability,cause,confused', [
    (1025, A.POISON_PUPPETEER, A.NONE, Cause.MOVE, True),
    (151, A.POISON_PUPPETEER, A.NONE, Cause.MOVE, False),
    (1025, A.POISON_PUPPETEER, A.OWN_TEMPO, Cause.MOVE, False),
    (1025, A.POISON_PUPPETEER, A.NEUTRALIZING_GAS, Cause.MOVE, False),
    (1025, A.POISON_PUPPETEER, A.NONE, Cause.SWITCH, False),
    (1025, A.POISON_PUPPETEER, A.NONE, Cause.CONTACT, False),
    (1025, A.NONE, A.NONE, Cause.MOVE, False),
])
def test_poison_puppeteer_requires_its_own_move_poison(neutral_type, species, ability, target_ability, cause, confused):
    """Only the effective ability on an original Pecharunt responds to a move."""
    key, state = neutral_type
    state = update_active_fields(state, 1, species=jnp.array([species]), ability=jnp.array([ability]))
    state = update_active_fields(state, 0, ability=jnp.array([target_ability]))
    _, out = inflict(key, state, 0, jnp.array([Status.POISON]), source=1, cause=cause)
    assert out.active_field('status', 0)[0] == Status.POISON
    assert bool(out.volatile_status.confusion_turns[0, 0]) == confused


@pytest.mark.parametrize('pecharunt_fast', [False, True])
@pytest.mark.parametrize('trick_room', [False, True])
def test_status_callback_speed_order_and_lum(neutral_type, pecharunt_fast, trick_room):
    """Both status reactions precede the original target's Lum Berry."""
    key, state = neutral_type
    state = update_active_fields(state, 0, species=jnp.array([1025]), ability=jnp.array([A.POISON_PUPPETEER]))
    state = update_active_fields(state, 1, ability=jnp.array([A.SYNCHRONIZE]), item=jnp.array([I.LUM_BERRY]))
    base = state.boosts.normal_boosts
    speeds = base.at[0, StatEnum.SPEED].set(6 if pecharunt_fast else -6)
    state = state.replace(boosts=state.boosts.replace(normal_boosts=speeds),
                          trick_room_duration=jnp.int32(5 if trick_room else 0))
    _, out = inflict(key, state, 1, jnp.array([Status.TOXIC]), source=0, cause=Cause.MOVE)
    events = out.events
    reply = jnp.argmax(events.valid & (events.kind == EventKind.STATUS) & (events.target == 0))
    confusion = jnp.argmax(events.valid & (events.kind == EventKind.CONDITION) & (events.after == 1))
    berry = jnp.argmax(events.valid & (events.kind == EventKind.ITEM))
    assert bool(confusion < reply) == (pecharunt_fast != trick_room)
    assert reply < berry and confusion < berry
    assert out.active_field('status', 0)[0] == Status.TOXIC
    assert out.active_field('status', 1)[0] == Status.NONE
    assert out.volatile_status.confusion_turns[1, 0] == 0


def test_malignant_chain_puppeteer_checks_successful_secondary(neutral_type):
    """A landed poisoning secondary can confuse. Shield Dust blocks both."""
    key, state = neutral_type
    state = update_active_fields(state, 0, species=jnp.array([1025]), ability=jnp.array([A.POISON_PUPPETEER]))
    move = make_move('Malignant Chain')
    effects = move.secondaries
    move = move.replace(secondaries=effects.replace(probabilities=effects.probabilities.at[0].set(1.)))
    for target_ability, expected in ((A.NONE, True), (A.SHIELD_DUST, False), (A.IMMUNITY, False)):
        candidate = update_active_fields(state, 1, ability=jnp.array([target_ability]))
        _, out = apply_secondaries(key, candidate, jnp.int32(0), move)
        assert (out.active_field('status', 1)[0] == Status.TOXIC) == expected
        assert bool(out.volatile_status.confusion_turns[1, 0]) == expected


def test_baneful_bunker_uses_its_own_move_source(neutral_type):
    """A defending Pecharunt is the source of Baneful Bunker's move poison."""
    key, state = neutral_type
    state = update_active_fields(state, 0, species=jnp.array([1025]), ability=jnp.array([A.POISON_PUPPETEER]))
    v = state.volatile_status
    state = state.replace(volatile_status=v.replace(protection=v.protection.replace(
        protected=v.protection.protected.at[0, 0].set(True),
        protection_kind=v.protection.protection_kind.at[0, 0].set(ProtectionKind.BANEFUL_BUNKER))))
    _, out, _, branch, _, _ = prepare_hit(key, state, jnp.int32(1), make_move('Tackle'))
    assert branch == 5
    assert out.active_field('status', 1)[0] == Status.POISON
    assert out.volatile_status.confusion_turns[1, 0] > 0
    events = out.events
    applied = events.valid & (events.kind == EventKind.STATUS) & (events.after == Status.POISON)
    assert jnp.any(applied & (events.source == 0) & (events.move == 661))


@pytest.mark.parametrize('move,hp,substitute,source_ability,hits,expected', [
    ('Earthquake', 1, 0, A.MOLD_BREAKER, 1, 1),
    ('False Swipe', 1, 0, A.NONE, 1, 1),
    ('Earthquake', 100, 20, A.NONE, 1, 0),
    ('Psychic', 100, 0, A.NONE, 1, 0),
    ('Bullet Seed', 300, 0, A.NONE, 3, 2),
])
def test_toxic_debris_only_on_actual_physical_hits(neutral_type, move, hp, substitute, source_ability, hits, expected):
    """Physical hits can trigger on a faint or at one HP, up to two layers."""
    key, state = neutral_type
    state = equip_move(state, move, 1)
    state = update_active_fields(state, 1, ability=jnp.array([source_ability]))
    state = update_active_fields(state, 0, ability=jnp.array([A.TOXIC_DEBRIS]), current_hp=jnp.array([hp]))
    v = state.volatile_status
    state = state.replace(volatile_status=v.replace(substitute_hp=v.substitute_hp.at[0, 0].set(substitute)))
    move = make_move(move)
    for index in range(hits):
        key, state, _, _ = damaging_hit(key, state, jnp.int32(1), move, jnp.int32(index))
        assert state.hit_results[index].outcome == HitOutcome.HIT
    assert list(state.hazards.toxic_spikes[:, 0]) == [0, expected]
    assert state.known_abilities[0, 0] == (A.TOXIC_DEBRIS if expected else -1)


def test_status_reaction_projection():
    """Reviewed names resolve through the curated team entry point."""
    names = ('Synchronize', 'Poison Puppeteer', 'Toxic Debris')
    abilities = (A.SYNCHRONIZE, A.POISON_PUPPETEER, A.TOXIC_DEBRIS)
    sets = load_sets()[:6]
    configured = [replace(config, ability=name) for config, name in zip(sets[:3], names, strict=True)]
    pool, reports = make_ability_pool([*configured, *sets[3:]])
    assert jnp.array_equal(pool.ability[:3, 0], jnp.array(abilities))
    assert all(report['ability'] is None for report in reports[:3])
