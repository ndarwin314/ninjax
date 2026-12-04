"""Position-owned Future Sight and Doom Desire attacks."""
from functools import partial

import jax
import jax.numpy as jnp
from jax import random

from ninjax.calculations.damage import compute_base_damage, compute_base_power, compute_damage_multipliers, critical_hit_chance, hit_type_effectiveness
from ninjax.calculations.stats import StatBoosts, boosted_stats_helper
from ninjax.enums.abilities import AbilityEnum
from ninjax.enums.items import ItemEnum
from ninjax.enums.moves import MoveType
from ninjax.enums.pokemon import StatEnum, Type
from ninjax.moves.finalization import after_move_finished
from ninjax.moves.model import Move
from ninjax.moves.properties import move_accuracy_from_fields, substitute_intercepts
from ninjax.records.events import Cause, EventKind, emit
from ninjax.records.hits import HitOutcome, HitRecipient, record_hit
from ninjax.side.faint_effects import resolve_faints
from ninjax.side.hp_effects import take_damage_value
from ninjax.side.illusion import break_illusion
from ninjax.side.item_effects import after_hit
from ninjax.side.field_conditions import set_terrain
from ninjax.side.form_effects import break_form_shield, shield_form
from ninjax.enums.field import TerrainEnum
from ninjax.side.updates import conditional_add_boosts
from ninjax.side.queries import ability_against_move, effective_weather, move_immune_from_fields, stat_modifier, stat_modifier_from_fields


def schedule_delayed_attack(state, player, move):
    """Bind a future hit to the opponent's active position and original caster."""
    target = 1 - player
    pending = state.delayed_attacks
    available = pending.turns[target, 0] == 0
    pending = pending.replace(
        turns=pending.turns.at[target, 0].set(jnp.where(available, 3, pending.turns[target, 0])),
        source_slot=pending.source_slot.at[target, 0].set(
            jnp.where(available, state.active_index[player, 0], pending.source_slot[target, 0])),
        move_id=pending.move_id.at[target, 0].set(
            jnp.where(available, move.identifier[0], pending.move_id[target, 0])))
    state = state.replace(delayed_attacks=pending)
    state = emit(state, EventKind.CONDITION, target, detail=move.identifier[0], after=1, enabled=available)
    return record_hit(state, 0, target, jnp.where(available, HitOutcome.HIT, HitOutcome.FAILED)), available


def _future_move(identifier):
    """Create the reference's hit-time Future Sight or Doom Desire payload."""
    psychic = identifier == 248
    return Move(move_type=jnp.array([MoveType.SPECIAL]), max_pp=jnp.array([1]),
        current_pp=jnp.array([1]), type=jnp.reshape(jnp.where(psychic, Type.PSYCHIC, Type.STEEL), (1,)),
        base_power=jnp.reshape(jnp.where(psychic, 120, 140), (1,)), accuracy=jnp.array([1.]),
        priority=jnp.array([0]), offensive_stat=jnp.array([StatEnum.SPECIAL_ATTACK]),
        defensive_stat=jnp.array([StatEnum.SPECIAL_DEFENSE]), crit_stage=jnp.array([0]),
        identifier=jnp.reshape(identifier, (1,)), protectable=jnp.array([False]))


def _substitute_hit(state, target, amount):
    """Apply damage to a Substitute without changing its owner's HP."""
    v = state.volatile_status
    hp = v.substitute_hp[target, 0]
    loss = jnp.minimum(hp, amount[0])
    state = state.replace(volatile_status=v.replace(
        substitute_hp=v.substitute_hp.at[target, 0].set(hp - loss),
        move_history=v.move_history.replace(last_damage=v.move_history.last_damage.at[target, 0].set(loss))))
    return emit(state, EventKind.CONDITION, target, detail=13, before=1, after=hp > loss)


def _target_hit(state, target, amount, source, slot, ability):
    """Commit direct attack damage attributed to the original caster's slot."""
    deferred = (ability[0] == AbilityEnum.BERSERK) | (ability[0] == AbilityEnum.ANGER_SHELL)
    return take_damage_value(state, target, amount, True, source=source,
                             attack_defender_ability=ability, source_slot=slot, activate_items=~deferred)


def _choose_source_leaf(active, live, original):
    """Select the active overlay only while the original caster remains active."""
    return jnp.where(active, live, original)


def _impact(key, state, target, source_slot, identifier):
    """Resolve the delayed hit using the original party Pokémon and current target."""
    source = 1 - target
    active = (state.active_index[source, 0] == source_slot) & (state.active_field('current_hp', source)[0] > 0)
    original = state.team[source, source_slot]
    live = state.effective_active[source]
    attacker = jax.tree.map(partial(_choose_source_leaf, active), live, original)
    ability = jnp.where(active, state.ability[source], AbilityEnum.NONE)
    item = jnp.where(active, state.effective_item(source), ItemEnum.NONE)
    attacker = attacker.replace(ability=ability, item=item)
    defender = state.combat_active[target]
    defender = defender.replace(item=state.effective_item(target))
    move = _future_move(identifier)
    move = move.replace(type=jnp.where(ability == AbilityEnum.NORMALIZE, Type.NORMAL, move.type))
    opposing_ability = ability_against_move(state, target, move)
    defender = defender.replace(ability=opposing_ability)
    weather = effective_weather(state.weather.weather, state.ability, state.active_field('current_hp'))
    gravity = state.grounding_override(target)
    immune = move_immune_from_fields(defender.type_list, opposing_ability, defender.item, move, gravity)
    key, accuracy_key, crit_key, damage_key = random.split(key, 4)
    stages = jnp.where(active, state.boosts.normal_boosts[source], jnp.zeros(6, jnp.int32))
    attack_boosts = StatBoosts(normal_boosts=stages, acc_boosts=jnp.zeros(2, jnp.int32))
    defense_boosts = state.boosts[target]
    accuracy = move_accuracy_from_fields(move, ability, opposing_ability, item,
        state.weather.weather, state.ability, state.active_field('current_hp'),
        jnp.where(active, state.boosts.acc_boosts[source, 0], 0), state.boosts.acc_boosts[target, 1],
        state.volatile_status.confusion_turns[target], gravity_active=state.gravity_duration > 0,
        lock_on=state.volatile_status.glaive_rush[target, 0])
    missed = random.uniform(accuracy_key) >= accuracy[0]
    focus = jnp.where(active, state.volatile_status.focus_energy[source, 0], False)
    chance = critical_hit_chance(move, ability, item, focus, defender.is_poisoned)
    crit = (random.uniform(crit_key) < chance[0]) & (opposing_ability[0] != AbilityEnum.BATTLE_ARMOR)
    attacker_raw = jnp.where(active, state.active_stats(source), attacker.stat_table.stats)
    defender_raw = state.active_stats(target)
    wonder = state.wonder_room_duration > 0
    defense, special_defense = defender_raw[StatEnum.DEFENSE], defender_raw[StatEnum.SPECIAL_DEFENSE]
    defender_raw = defender_raw.at[StatEnum.DEFENSE].set(jnp.where(wonder, special_defense, defense))
    defender_raw = defender_raw.at[StatEnum.SPECIAL_DEFENSE].set(jnp.where(wonder, defense, special_defense))
    attack_stats = boosted_stats_helper(attacker_raw, attack_boosts,
        crit | (opposing_ability == AbilityEnum.UNAWARE), opposing_ability == AbilityEnum.UNAWARE)
    defense_stats = boosted_stats_helper(defender_raw, defense_boosts,
        ability == AbilityEnum.UNAWARE, crit | (ability == AbilityEnum.UNAWARE))
    raw, effectiveness = hit_type_effectiveness(move.type, defender.type_list, opposing_ability,
                                                gravity, move.effectiveness_rule)
    power = compute_base_power(attacker, defender, move, state.terrain, weather,
                               state.gravity_duration > 0, raw_effectiveness=raw,
                               analytic_boost=True, electric_charge=active & state.volatile_status.electric_charge[source, 0],
                               supreme_overlord_fallen=state.volatile_status.ability_state.supreme_overlord_fallen[source, 0])
    offense = stat_modifier_from_fields(move.offensive_stat, item[0], ability[0], attacker.species[0],
        attacker.type_list, attacker.status[0], weather, state.terrain.terrain, -1, 0,
        jnp.where(active, state.volatile_status.ability_state.slow_start_turns[source, 0], 0))
    defense = stat_modifier(state, target, move.defensive_stat, weather, ability=opposing_ability[0])
    base = compute_base_damage(ability, opposing_ability, attacker.hp_percent, attacker.level,
        attack_stats, defense_stats, move, power, attacker.status, defender.status,
        offensive_modifier=offense, defensive_modifier=defense,
        stakeout_boost=state.volatile_status.entry_turn[target, 0] == state.turn_number)
    screen = (state.side_conditions.light_screen[target, 0] > 0) | (state.side_conditions.aurora_veil[target, 0] > 0)
    stab_types = jnp.where(active, state.effective_types(source, ignore_tera=True), original.type_list)
    damage = compute_damage_multipliers(attacker, defender, weather, move, base, crit,
        random.randint(damage_key, (), 85, 101) / 100, state.gravity_duration > 0,
        effectiveness=effectiveness, screen=screen, stab_types=stab_types,
        glaive_rush=state.volatile_status.glaive_rush[target, 0])
    outcome = jnp.where(immune, HitOutcome.IMMUNE, jnp.where(missed, HitOutcome.MISS, HitOutcome.HIT))
    state = record_hit(state, 0, target, outcome)
    state = emit(state, EventKind.IMMUNE, target, detail=identifier, enabled=immune)
    state = emit(state, EventKind.MISS, target, detail=identifier, enabled=missed & ~immune)
    intercepted = substitute_intercepts(state.volatile_status.substitute_hp[target, 0],
        ability[0], jnp.bool_(False), jnp.bool_(False), jnp.bool_(False))
    hit = (outcome == HitOutcome.HIT) & (state.active_field('current_hp', target)[0] > 0)
    return key, jax.lax.cond(hit, partial(_apply_hit, target=target, source=source, slot=source_slot,
        ability=opposing_ability, intercepted=intercepted, damage=damage, move=move,
        effectiveness=raw, active=active), _identity, state)


def _identity(state):
    """Keep state when no delayed damage can be applied."""
    return state


def _apply_hit(state, *, target, source, slot, ability, intercepted, damage, move, effectiveness, active):
    """Apply the hit to its recipient and run represented target item reactions."""
    disguise, ice_face = shield_form(state, target, ability[0], move.move_type[0], ~intercepted)
    damage = jnp.where(disguise | ice_face, 0, damage)
    state = jax.lax.cond(intercepted, partial(_substitute_hit, target=target, amount=damage),
        partial(_target_hit, target=target, amount=damage, source=source, slot=slot, ability=ability), state)
    state = jax.lax.cond(~intercepted & (damage[0] > 0),
        partial(break_illusion, player=target), _identity, state)
    history = state.damage_history
    target_slot = state.active_index[target, 0]
    history = history.replace(times_attacked=history.times_attacked.at[target, target_slot].add(1))
    state = state.replace(damage_history=history)
    loss = state.volatile_status.move_history.last_damage[target, 0]
    state = record_hit(state, 0, target, HitOutcome.HIT,
        jnp.where(intercepted, HitRecipient.SUBSTITUTE, HitRecipient.POKEMON), loss)
    state = break_form_shield(state, target, disguise, ice_face)
    reached = ~intercepted & ~disguise & ~ice_face
    # Weakness Policy and Absorb Bulb belong to the target and can activate
    # even after the source has left the field.
    state = jax.lax.cond(reached,
        partial(after_hit, attacker=source, move=move, damage=damage, effectiveness=effectiveness), _identity, state)
    living = state.active_field('current_hp', target)[0] > 0
    state = conditional_add_boosts(state, target,
        reached & living & (ability[0] == AbilityEnum.STAMINA), StatEnum.DEFENSE, 1)
    state = set_terrain(state,
        jnp.where(reached & (ability[0] == AbilityEnum.SEED_SOWER), TerrainEnum.GRASSY, TerrainEnum.NONE), 5)
    state = after_move_finished(state, target, source, move, damage=jnp.where(intercepted, 0, loss))
    # The source's Life Orb event can only run while that same Pokémon is active.
    orb = active & (state.effective_item(source)[0] == ItemEnum.LIFE_ORB) & (
        state.ability[source, 0] != AbilityEnum.MAGIC_GUARD)
    return jax.lax.cond(orb, partial(_life_orb, player=source), _identity, state)


def _life_orb(state, *, player):
    """Charge Life Orb to the original caster only while it is active."""
    previous = state.event_context
    state = state.replace(event_context=previous.replace(source=player, cause=jnp.int32(Cause.RECOIL)))
    amount = jnp.maximum(1, state.active_stats(player)[0] // 10)
    state = take_damage_value(state, player, amount, False, source=player)
    return state.replace(event_context=previous)


def _advance_one(index, carry, *, order):
    """Tick and resolve one target position at residual order three."""
    key, state = carry
    target = order[index]
    pending = state.delayed_attacks
    turns = pending.turns[target, 0]
    due = turns == 1
    slot, ident = pending.source_slot[target, 0], pending.move_id[target, 0]
    pending = pending.replace(turns=pending.turns.at[target, 0].set(jnp.maximum(0, turns - 1)),
        source_slot=pending.source_slot.at[target, 0].set(jnp.where(due, -1, slot)),
        move_id=pending.move_id.at[target, 0].set(jnp.where(due, 0, ident)))
    state = state.replace(delayed_attacks=pending)
    return jax.lax.cond(due & (state.winner < 0), _resolve_due, _skip_due,
                        key, state, target, slot, ident)


def _resolve_due(key, state, target, slot, ident):
    """Resolve the pending move with an isolated event context and faint checkpoint."""
    old = state.event_context
    state = state.replace(event_context=old.replace(source=1-target, move_id=ident, cause=jnp.int32(Cause.MOVE)))
    state = emit(state, EventKind.CONDITION, target, detail=ident, before=1, after=0)
    key, state = _impact(key, state, target, slot, ident)
    return key, resolve_faints(state).replace(event_context=old)


def _skip_due(key, state, target, slot, ident):
    """Preserve key and state for a position without a due hit."""
    return key, state


def resolve_delayed_attacks(key, state, order):
    """Tick both position timers and resolve due hits in residual Speed order."""
    return jax.lax.fori_loop(0, 2, partial(_advance_one, order=order), (key, state))
