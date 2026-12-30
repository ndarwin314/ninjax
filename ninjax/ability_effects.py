"""Ability transitions using explicit lower-level state operations."""
from functools import partial
import os

import jax
import jax.numpy as jnp

from ninjax.ability_rules import (ENTRAINMENT_BLOCKED_ABILITIES, ROLE_PLAY_BLOCKED_ABILITIES,
    SWAP_BLOCKED_ABILITIES, TRACE_BLOCKED_ABILITIES, UNCHANGEABLE_ABILITIES, is_mold_breaker)
from ninjax.calculations.logic import quad_or
from ninjax.enums.abilities import AbilityEnum
from ninjax.enums.field import TerrainEnum, WeatherEnum
from ninjax.enums.items import ItemEnum
from ninjax.enums.pokemon import StatEnum, Status, Type
from ninjax.item_rules import ability_shield_active
from ninjax.knowledge import remember_item
from ninjax.records import pending
from ninjax.records.events import Cause, EventKind, RECORD_EVENTS, emit
from ninjax.side.field_conditions import set_terrain, set_weather
from ninjax.side.illusion import break_illusion
from ninjax.side.item_effects import cure_status, held_item_active, refresh_paradox
from ninjax.side.queries import contact_reactions_allowed
from ninjax.side.stat_effects import conditional_reduce_boosts
from ninjax.side.updates import conditional_add_boosts, update_active_fields


_CONTACT_GROUPED = os.environ.get("NINJAX_BENCH_PENDING_CONTACT_GROUPED") == "1"
_CONTACT_COMPACT = RECORD_EVENTS and os.environ.get(
    "NINJAX_BENCH_PENDING_CONTACT_COMPACT",
    "0" if "NINJAX_BENCH_PENDING_CONTACT" in os.environ else "1",
) == "1"


def _identity(s):
    """Preserve the operand when a conditional effect is skipped."""
    return s


def _cure_active_conditions(state, *, player, ability, major, confusion, taunt, infatuation):
    """Reveal the curing ability and clear only the conditions it cures."""
    previous = state.event_context
    state = state.replace(event_context=previous.replace(
        source=jnp.asarray(player, jnp.int32), move_id=jnp.int32(0), cause=jnp.int32(Cause.OTHER)))
    slot = state.active_index[player, 0]
    state = state.replace(known_abilities=state.known_abilities.at[player, slot].set(ability))
    state = emit(state, EventKind.ABILITY, player, detail=ability)
    state = jax.lax.cond(major, partial(cure_status, player=player), _identity, state)
    v = state.volatile_status
    confusion_turns = v.confusion_turns.at[player, 0].set(jnp.where(confusion, 0, v.confusion_turns[player, 0]))
    taunt_turns = v.restrictions.taunt_turns.at[player, 0].set(jnp.where(taunt, 0, v.restrictions.taunt_turns[player, 0]))
    state = state.replace(volatile_status=v.replace(confusion_turns=confusion_turns,
        restrictions=v.restrictions.replace(taunt_turns=taunt_turns),
        infatuation_source_slot=v.infatuation_source_slot.at[player, 0].set(
            jnp.where(infatuation, -1, v.infatuation_source_slot[player, 0]))))
    state = emit(state, EventKind.CONDITION, player, detail=12, before=1, after=0, enabled=confusion)
    state = emit(state, EventKind.CONDITION, player, detail=269, before=1, after=0, enabled=taunt)
    state = emit(state, EventKind.CONDITION, player, detail=213, before=1, after=0, enabled=infatuation)
    return state.replace(event_context=previous)


def _update_ability_cures(player, state):
    """Check the represented onUpdate cures for one surviving holder."""
    ability = state.ability[player, 0]
    status = state.active_field('status', player)[0]
    major = (
        ((status == Status.PARALYZE) & (ability == AbilityEnum.LIMBER)) |
        ((status == Status.SLEEP) & ((ability == AbilityEnum.INSOMNIA) | (ability == AbilityEnum.VITAL_SPIRIT))) |
        ((status == Status.FREEZE) & (ability == AbilityEnum.MAGMA_ARMOR)) |
        (((status == Status.POISON) | (status == Status.TOXIC)) & (ability == AbilityEnum.IMMUNITY)) |
        ((status == Status.BURN) & ((ability == AbilityEnum.WATER_VEIL) |
                                  (ability == AbilityEnum.WATER_BUBBLE) | (ability == AbilityEnum.THERMAL_EXCHANGE))))
    v = state.volatile_status
    confusion = (ability == AbilityEnum.OWN_TEMPO) & (v.confusion_turns[player, 0] > 0)
    taunt = (ability == AbilityEnum.OBLIVIOUS) & (v.restrictions.taunt_turns[player, 0] > 0)
    infatuation = (ability == AbilityEnum.OBLIVIOUS) & (v.infatuation_source_slot[player, 0] >= 0)
    ready = ((major | confusion | taunt | infatuation) & (state.active_field('current_hp', player)[0] > 0) &
             (state.winner < 0))
    return jax.lax.cond(ready, partial(_cure_active_conditions, player=player, ability=ability,
        major=major, confusion=confusion, taunt=taunt, infatuation=infatuation), _identity, state)


@jax.jit
def update_ability_cures(state):
    """Run represented ability cures after the active move and item updates."""
    return jax.lax.fori_loop(0, 2, _update_ability_cures, state)


def underlying_ability(base_ability, override):
    """Resolve scalar ability identity, ignoring effect suppression.

    A negative override means the active Pokémon's stored ability is used.
    """
    return jnp.where(override >= 0, override, base_ability)


def frisk(state, source):
    """Reveal a living opponent's held item; an empty item slot reveals nothing."""
    target = 1-source
    item = state.active.item[target, 0]
    enabled = (state.ability[source, 0] == AbilityEnum.FRISK) & (
        state.active.current_hp[source, 0] > 0) & (state.active.current_hp[target, 0] > 0) & (item != ItemEnum.NONE)
    state = remember_item(state, target, item, enabled)
    previous_source = state.event_context.source
    state = state.replace(event_context=state.event_context.replace(source=jnp.asarray(source, jnp.int32)))
    state = emit(state, EventKind.ABILITY, source, detail=AbilityEnum.FRISK, enabled=enabled)
    state = emit(state, EventKind.ITEM_REVEALED, target, detail=item, enabled=enabled)
    return state.replace(event_context=state.event_context.replace(source=previous_source))


def prepare_type_change(state, player, move):
    """Apply Gen 9 Protean/Libero once per switch, only on an actual type change."""

    mon = state.active[player]
    used = state.volatile_status.ability_state.libero_used[player, 0]
    # A monotype matching the move does not consume the activation; a dual
    # type containing it still changes to a monotype and does consume it.
    extra = state.volatile_status.properties.added_type
    matching = (mon.type_list[0] == move.type[0]) & (mon.type_list[1] == Type.NONE) & (extra[player, 0] == Type.NONE)
    trigger = (state.ability[player, 0] == AbilityEnum.PROTEAN) & ~used & ~matching & (
        move.type[0] != Type.NONE) & ~mon.is_terastallized[0] & move.implemented[0]
    types = jnp.where(trigger, jnp.array([move.type[0], Type.NONE]), mon.type_list)
    needs_type = (move.identifier[0] == 892) | (move.identifier[0] == 682)
    required = jnp.where(move.identifier[0] == 892, Type.ELECTRIC, Type.FIRE)
    trigger &= ~needs_type | jnp.any(state.effective_types(player, include_added=True) == required)
    state = update_active_fields(state, player, type_list=jnp.where(trigger, types, mon.type_list))
    v = state.volatile_status
    state = state.replace(volatile_status=v.replace(properties=v.properties.replace(
        added_type=extra.at[player, 0].set(jnp.where(trigger, Type.NONE, extra[player, 0])))))
    state = emit(state, EventKind.ABILITY, player, detail=state.ability[player, 0], enabled=trigger)
    return state.replace(volatile_status=state.volatile_status.replace(ability_state=state.volatile_status.ability_state.replace(libero_used=state.volatile_status.ability_state.libero_used.at[player, 0].set(used | trigger))))


@jax.jit
def start_ability(state, side_idx, entering=False):
    """Start represented switch-in and newly acquired ability effects."""
    ability = state.ability[side_idx, 0]
    ability_state = state.volatile_status.ability_state
    fallen = jnp.where(ability == AbilityEnum.SUPREME_OVERLORD,
                       jnp.minimum(state.damage_history.total_fainted[side_idx], 5),
                       ability_state.supreme_overlord_fallen[side_idx, 0])
    slow = jnp.where(ability == AbilityEnum.SLOW_START, 5, ability_state.slow_start_turns[side_idx, 0])
    v = state.volatile_status
    active = v.entry_turn[side_idx, 0] < state.turn_number
    already_acted = v.move_history.move_result[side_idx, 0] != 0
    pending = v.queued_move.pending_move[side_idx, 0]
    loaf = jnp.where(ability == AbilityEnum.TRUANT,
                     ~jnp.asarray(entering) & active & (already_acted | ~pending),
                     ability_state.truant_loaf[side_idx, 0])
    state = state.replace(volatile_status=state.volatile_status.replace(
        ability_state=ability_state.replace(
            supreme_overlord_fallen=ability_state.supreme_overlord_fallen.at[side_idx, 0].set(fallen),
            gluttony_gas_ended=ability_state.gluttony_gas_ended.at[side_idx, 0].set(jnp.where(
                ability == AbilityEnum.GLUTTONY, False, ability_state.gluttony_gas_ended[side_idx, 0])),
            slow_start_turns=ability_state.slow_start_turns.at[side_idx, 0].set(slow),
            truant_loaf=ability_state.truant_loaf.at[side_idx, 0].set(loaf))))
    defender_ability = state.ability[1-side_idx]
    # activate weather abilities if target is alive
    # we abuse the choice to WeatherEnum.NONE=0 to simplify the logic

    previous_weather = state.weather.weather
    previous_terrain = state.terrain.terrain
    new_weather = (jnp.logical_or(ability==AbilityEnum.DROUGHT, ability==AbilityEnum.ORICHALCUM_PULSE) * WeatherEnum.SUN +
                   (ability==AbilityEnum.DRIZZLE) * WeatherEnum.RAIN +
                   (ability==AbilityEnum.SAND_STREAM) * WeatherEnum.SANDSTORM +
                   (ability==AbilityEnum.SNOW_WARNING) * WeatherEnum.SNOW)
    state = set_weather(state, new_weather, 5)

    # terrain, same deal as weather
    new_terrain = (jnp.logical_or(ability==AbilityEnum.ELECTRIC_SURGE, ability==AbilityEnum.HADRON_ENGINE) * TerrainEnum.ELECTRIC +
                   (ability==AbilityEnum.PSYCHIC_SURGE) * TerrainEnum.PSYCHIC +
                   (ability==AbilityEnum.GRASSY_SURGE) * TerrainEnum.GRASSY +
                   (ability==AbilityEnum.MISTY_SURGE) * TerrainEnum.MISTY)
    state = set_terrain(state, new_terrain, 5)

    # intimidate
    is_intimidate = ability == AbilityEnum.INTIMIDATE
    is_intimidate_immune = quad_or(
        defender_ability==AbilityEnum.OBLIVIOUS,
        defender_ability==AbilityEnum.OWN_TEMPO,
        defender_ability==AbilityEnum.INNER_FOCUS,
        defender_ability==AbilityEnum.SCRAPPY,
    )
    intimidate_activated = jnp.logical_and(is_intimidate, 1-is_intimidate_immune)
    old_attack = state.boosts.normal_boosts[1-side_idx, StatEnum.ATTACK]
    state = conditional_reduce_boosts(state, 1-side_idx, intimidate_activated, StatEnum.ATTACK, 1, True,
                                      source=side_idx)
    rattled = ((ability == AbilityEnum.INTIMIDATE) & (defender_ability[0] == AbilityEnum.RATTLED) &
               (state.active.current_hp[1-side_idx, 0] > 0) &
               (state.boosts.normal_boosts[1-side_idx, StatEnum.ATTACK] != old_attack))
    state = conditional_add_boosts(state, 1-side_idx, rattled, StatEnum.SPEED, 1)
    # Download compares stage-adjusted defenses without item/ability modifiers.
    defenses = state.raw_boosted_stats[1-side_idx]
    download_stat = jnp.where(defenses[StatEnum.DEFENSE] < defenses[StatEnum.SPECIAL_DEFENSE], StatEnum.ATTACK, StatEnum.SPECIAL_ATTACK)
    state = conditional_add_boosts(state, side_idx, (ability == AbilityEnum.DOWNLOAD) & (state.active.current_hp[1-side_idx, 0] > 0), download_stat, 1)
    state = conditional_add_boosts(state, side_idx,
        (entering & (ability == AbilityEnum.WIND_RIDER)) & (state.side_conditions.tailwind[side_idx, 0] > 0), StatEnum.ATTACK, 1)
    # Embody Aspect starts again when a terastallized Ogerpon re-enters.
    aspect = jnp.select((ability == AbilityEnum.EMBODY_ASPECT_TEAL,
                         ability == AbilityEnum.EMBODY_ASPECT_WELLSPRING,
                         ability == AbilityEnum.EMBODY_ASPECT_HEARTHFLAME,
                         ability == AbilityEnum.EMBODY_ASPECT_CORNERSTONE),
                        (StatEnum.SPEED, StatEnum.SPECIAL_DEFENSE,
                         StatEnum.ATTACK, StatEnum.DEFENSE), default=0)
    state = conditional_add_boosts(state, side_idx, entering & (aspect != 0), aspect, 1)
    old_source = state.event_context.source
    state = state.replace(event_context=state.event_context.replace(source=jnp.asarray(side_idx, jnp.int32)))
    as_one = (ability == AbilityEnum.AS_ONE_CHILLING) | (ability == AbilityEnum.AS_ONE_GRIM)
    reveal_start = (is_mold_breaker(ability) | (ability == AbilityEnum.COMATOSE) |
                    (ability == AbilityEnum.PRESSURE) | (ability == AbilityEnum.SLOW_START) | as_one |
                    ((ability == AbilityEnum.SUPREME_OVERLORD) & (fallen > 0)))
    slot = state.active_index[side_idx, 0]
    known = state.known_abilities
    state = state.replace(known_abilities=known.at[side_idx, slot].set(
        jnp.where(reveal_start, ability, known[side_idx, slot])))
    state = emit(state, EventKind.ABILITY, side_idx, detail=ability,
                 enabled=reveal_start | (state.weather.weather != previous_weather) |
                         (state.terrain.terrain != previous_terrain))
    state = emit(state, EventKind.ABILITY, side_idx, detail=AbilityEnum.UNNERVE, enabled=as_one)
    state = state.replace(event_context=state.event_context.replace(source=old_source))
    state = _royal_ability_start(state, side_idx, ability)
    return frisk(state, side_idx)


def _contains(abilities, identity):
    """Test a current identity against one of the static mechanic lists."""
    return jnp.any(jnp.asarray(abilities, jnp.int32) == identity)


def _shield_blocks(state, player, eligible):
    """Recognize and reveal an active Ability Shield on a valid mutation."""
    shield = eligible & ability_shield_active(state.active_field('item', player)[0],
        state.magic_room_duration, state.volatile_status.embargo_turns[player, 0])
    state = remember_item(state, player, ItemEnum.ABILITY_SHIELD, shield)
    return emit(state, EventKind.ITEM_REVEALED, player, detail=ItemEnum.ABILITY_SHIELD, enabled=shield), shield


def _clear_ability_activation(state, player):
    """Clear state belonging to an ended or replaced ability."""
    state = break_illusion(state, player)
    v = state.volatile_status
    a = v.ability_state
    return state.replace(volatile_status=v.replace(ability_state=a.replace(
        paradox_stat=a.paradox_stat.at[player, 0].set(-1),
        paradox_booster=a.paradox_booster.at[player, 0].set(False),
        flash_fire=a.flash_fire.at[player, 0].set(False),
        supreme_overlord_fallen=a.supreme_overlord_fallen.at[player, 0].set(0),
        gluttony_gas_ended=a.gluttony_gas_ended.at[player, 0].set(False),
        slow_start_turns=a.slow_start_turns.at[player, 0].set(0),
        truant_loaf=a.truant_loaf.at[player, 0].set(False),
        unburden=a.unburden.at[player, 0].set(False),
        cud_chew_item=a.cud_chew_item.at[player, 0].set(ItemEnum.NONE),
        cud_chew_turns=a.cud_chew_turns.at[player, 0].set(0),
        libero_used=a.libero_used.at[player, 0].set(False))))


def install_ability(state, player, identity):
    """Install an already validated identity without running start hooks."""
    state = _clear_ability_activation(state, player)
    v = state.volatile_status
    state = state.replace(volatile_status=v.replace(ability_state=v.ability_state.replace(
        ability_override=v.ability_state.ability_override.at[player, 0].set(identity))))
    slot = state.active_index[player, 0]
    state = state.replace(known_abilities=state.known_abilities.at[player, slot].set(identity))
    return emit(state, EventKind.ABILITY, player, detail=identity, after=identity)


def _start_new_ability(state, player):
    """Run start hooks and cure existing sleep for a new sleep immunity."""
    identity = state.ability[player, 0]
    wake = ((identity == AbilityEnum.INSOMNIA) | (identity == AbilityEnum.VITAL_SPIRIT)) & (
        state.active_field('status', player)[0] == Status.SLEEP)
    state = jax.lax.cond(wake, partial(cure_status, player=player), _identity, state)
    return refresh_paradox(start_ability(state, player))


def _install_and_start(state, *, player, identity):
    """Replace an ability and immediately start its effective replacement."""
    return _start_new_ability(install_ability(state, player, identity), player)


def _swap_abilities(state, *, player, own, other):
    """Commit both identities before either participant runs a start hook."""
    target = 1-player
    state = install_ability(install_ability(state, player, other), target, own)
    return _start_new_ability(_start_new_ability(state, target), player)


def swap_abilities(state, player):
    """Apply Skill Swap or Wandering Spirit as one atomic ability exchange."""
    own, other = state.ability_identity[player, 0], state.ability_identity[1-player, 0]
    eligible = (~_contains(SWAP_BLOCKED_ABILITIES, own) & ~_contains(SWAP_BLOCKED_ABILITIES, other)
                & jnp.all(state.active_field('current_hp') > 0))
    state, shield = _shield_blocks(state, 1-player, eligible)
    state, own_shield = _shield_blocks(state, player, eligible & ~shield)
    success = eligible & ~shield & ~own_shield
    return jax.lax.cond(success, partial(_swap_abilities, player=player, own=own, other=other),
                        _identity, state), success


def override_ability(state, target, identity, eligible):
    """Replace one eligible mutable ability unless Ability Shield prevents it."""
    old = state.ability_identity[target, 0]
    allowed = eligible & (old != identity) & ~_contains(UNCHANGEABLE_ABILITIES, old) & (
        state.active_field('current_hp', target)[0] > 0)
    state, shield = _shield_blocks(state, target, allowed)
    success = allowed & ~shield
    return jax.lax.cond(success, partial(_install_and_start, player=target, identity=identity),
                        _identity, state), success


@jax.jit
def suppress_ability(state, target, enabled=True):
    """Apply Gastro Acid without erasing the ability that will be restored."""
    a = state.volatile_status.ability_state
    identity = state.ability_identity[target, 0]
    allowed = enabled & ~a.ability_suppressed[target, 0] & ~_contains(UNCHANGEABLE_ABILITIES, identity) & (
        state.active_field('current_hp', target)[0] > 0)
    state, shield = _shield_blocks(state, target, allowed)
    success = allowed & ~shield
    state = jax.lax.cond(success, partial(_clear_ability_activation, player=target), _identity, state)
    v = state.volatile_status
    return state.replace(volatile_status=v.replace(ability_state=v.ability_state.replace(
        ability_suppressed=a.ability_suppressed.at[target, 0].set(a.ability_suppressed[target, 0] | success)))), success


@jax.jit
def ability_move(state, player, ident):
    """Resolve ability identity moves through common eligibility and lifecycle."""
    target = 1-player
    own, other = state.ability_identity[player, 0], state.ability_identity[target, 0]
    role_play = ident == 272
    entrainment = ident == 494
    receiver = jnp.where(role_play, player, target)
    replacement = jnp.select((role_play, entrainment, ident == 493),
                             (other, own, AbilityEnum.SIMPLE), default=AbilityEnum.INSOMNIA)
    eligible = jnp.where(role_play, ~_contains(ROLE_PLAY_BLOCKED_ABILITIES, other),
                         (other != AbilityEnum.TRUANT) &
                         (~entrainment | ~_contains(ENTRAINMENT_BLOCKED_ABILITIES, own)))
    branch = jnp.select((ident == 285, ident == 380), (1, 2), default=0)
    state, success = jax.lax.switch(branch, (
        partial(_ability_override, player=receiver, ability=replacement, allowed=eligible),
        partial(_ability_swap, player=player), partial(_ability_suppress, target=target)), state)
    wake = (ident == 388) & success & (state.active_field('status', target)[0] == Status.SLEEP)
    state = jax.lax.cond(wake, partial(cure_status, player=target), _identity, state)
    return state, success


def _ability_override(state, *, player, ability, allowed):
    """Adapt an ability replacement to the move dispatcher."""
    return override_ability(state, player, ability, allowed)


def _ability_swap(state, *, player):
    """Adapt an ability swap to the move dispatcher."""
    return swap_abilities(state, player)


def _ability_suppress(state, *, target):
    """Adapt Gastro Acid to the move dispatcher."""
    return suppress_ability(state, target)


def worry_seed(state, attacker):
    """Apply Worry Seed via the shared override lifecycle."""
    return ability_move(state, attacker, jnp.int32(388))[0]


@jax.jit
def refresh_trace_player(player, state):
    """Retry Trace when a living foe has a copyable ability."""
    target = 1-player
    identity = state.ability_identity[target, 0]
    eligible = (state.ability[player, 0] == AbilityEnum.TRACE) & (identity != AbilityEnum.NONE) & (
        state.active_field('current_hp', target)[0] > 0) & ~_contains(TRACE_BLOCKED_ABILITIES, identity)
    return jax.lax.cond(eligible, partial(_trace, player=player, identity=identity), _identity, state)


def _trace(state, *, player, identity):
    """Copy a valid foe ability, accounting for the wearer's Ability Shield."""
    return override_ability(state, player, identity, True)[0]


@jax.jit
def resume_ability(state, player, original, gas_ended=False):
    """Restart a surviving unchanged holder's ability after suppression ends."""
    previous_delay = state.volatile_status.ability_state.gluttony_gas_ended[player, 0]
    ready = (original == AbilityEnum.NONE) & (state.ability[player, 0] != AbilityEnum.NONE) & (
        state.active_field('current_hp', player)[0] > 0)
    state = jax.lax.cond(ready, partial(_start_new_ability, player=player), _identity, state)
    v = state.volatile_status
    a = v.ability_state
    delayed = ready & (jnp.asarray(gas_ended) | previous_delay) & (
        state.ability[player, 0] == AbilityEnum.GLUTTONY)
    return state.replace(volatile_status=v.replace(ability_state=a.replace(
        gluttony_gas_ended=a.gluttony_gas_ended.at[player, 0].set(
            a.gluttony_gas_ended[player, 0] | delayed))))


@jax.jit
def ability_contact_reaction(state, attacker, defender_ability, contact):
    """Apply ability-changing contact reactions on a direct damaging hit."""
    if _CONTACT_COMPACT or _CONTACT_GROUPED:
        return contact_events_compact(state, attacker, defender_ability, contact, grouped=_CONTACT_GROUPED)
    return contact_events(state, attacker, defender_ability, contact, buffered=pending.CONTACT)


def contact_events(state, attacker, defender_ability, contact, *, buffered):
    """Run the historical contact path or its 16-row benchmark variant."""
    history = state.events
    if buffered:
        # Wandering Spirit installs both identities before running either start hook.
        state = state.replace(events=pending.empty_pending(16))
    item = jnp.where(held_item_active(state, attacker), state.active_field('item', attacker)[0], ItemEnum.NONE)
    allowed = contact & contact_reactions_allowed(state.ability[attacker, 0], item)
    aroma = (defender_ability == AbilityEnum.LINGERING_AROMA) | (defender_ability == AbilityEnum.MUMMY)
    branch = jnp.select((allowed & aroma, allowed & (defender_ability == AbilityEnum.WANDERING_SPIRIT)),
                        (1, 2), default=0)
    state = jax.lax.switch(branch, (_identity,
        partial(_contact_override, player=attacker, identity=defender_ability),
        partial(_contact_swap, player=attacker)), state)
    if buffered:
        state = state.replace(events=pending.commit_pending(history, state.events))
    return state


def _contact_install(state, *, player, identity):
    """Install an identity for an enabled contact reaction."""
    return install_ability(state, player, identity)


def _contact_start(state, *, player):
    """Run the acquired ability's start hooks."""
    return _start_new_ability(state, player)


def contact_events_compact(state, attacker, defender_ability, contact, *, grouped=False):
    """Resolve contact reactions using separate bounded lifecycle operations.

    The shield checks emit at most one row. Each install emits at most two
    rows. One start can emit at most eight rows across wake, start effects,
    and both players' paradox refresh. Preserve the original install-before-
    start order for Wandering Spirit.
    """
    target = 1 - attacker
    item = jnp.where(held_item_active(state, attacker), state.active_field('item', attacker)[0], ItemEnum.NONE)
    allowed = contact & contact_reactions_allowed(state.ability[attacker, 0], item)
    aroma = (defender_ability == AbilityEnum.LINGERING_AROMA) | (defender_ability == AbilityEnum.MUMMY)
    override = allowed & aroma
    swap = allowed & (defender_ability == AbilityEnum.WANDERING_SPIRIT)
    own = state.ability_identity[attacker, 0]
    other = state.ability_identity[target, 0]
    override_ok = override & (own != defender_ability) & ~_contains(UNCHANGEABLE_ABILITIES, own) & (
        state.active_field('current_hp', attacker)[0] > 0)
    swap_ok = swap & ~_contains(SWAP_BLOCKED_ABILITIES, own) & ~_contains(SWAP_BLOCKED_ABILITIES, other) & (
        jnp.all(state.active_field('current_hp') > 0))

    history = state.events
    state = state.replace(events=pending.empty_pending(1))
    state, target_shield = _shield_blocks(state, target, swap_ok)
    state, own_shield = _shield_blocks(state, attacker, override_ok | (swap_ok & ~target_shield))
    blocks = (state.events,)
    swap_success = swap_ok & ~target_shield & ~own_shield
    override_success = override_ok & ~own_shield
    changed = swap_success | override_success
    first_identity = jnp.where(swap_success, other, defender_ability)
    # Only the core flows between operations. Record each event with the
    # identity and context at emission time, before subsequent installs.
    operations = (
        (changed, partial(_contact_install, player=attacker, identity=first_identity), 2),
        (swap_success, partial(_contact_install, player=target, identity=own), 2),
        (swap_success, partial(_contact_start, player=target), 8),
        (changed, partial(_contact_start, player=attacker), 8),
    )
    for enabled, operation, size in operations:
        state = state.replace(events=pending.empty_pending(size))
        state = jax.lax.cond(enabled, operation, _identity, state)
        blocks += (state.events,)
    if grouped:
        history = pending.commit_pending(history, *blocks)
    else:
        for block in blocks:
            history = pending.commit_pending(history, block)
    return state.replace(events=history)


def _contact_override(state, *, player, identity):
    """Give a contact attacker the defender's ability."""
    return override_ability(state, player, identity, True)[0]


def _contact_swap(state, *, player):
    """Apply Wandering Spirit's atomic exchange."""
    return swap_abilities(state, player)[0]


def _royal_ability_start(state, player, identity):
    """Intrepid Sword and Dauntless Shield activate once per Pokémon each battle."""
    sword = identity == AbilityEnum.INTREPID_SWORD
    shield = identity == AbilityEnum.DAUNTLESS_SHIELD
    ability = jnp.where(sword, 0, 1)
    stat = jnp.where(sword, StatEnum.ATTACK, StatEnum.DEFENSE)
    slot = state.active_index[player, 0]
    used = state.ability_once_used[player, slot, ability]
    activate = (sword | shield) & ~used & (state.active_field('current_hp', player)[0] > 0)
    state = state.replace(ability_once_used=state.ability_once_used.at[player, slot, ability].set(used | activate))
    state = conditional_add_boosts(state, player, activate, stat, 1)
    return emit(state, EventKind.ABILITY, player, detail=identity, enabled=activate)
