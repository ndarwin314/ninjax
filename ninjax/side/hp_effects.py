"""Damage and healing with protections, HP reactions and deferred faint records."""
from functools import partial

import chex
import jax
import jax.numpy as jnp

from ninjax.enums.abilities import AbilityEnum
from ninjax.enums.items import ItemEnum
from ninjax.enums.moves import ProtectionKind
from ninjax.item_rules import item_is_suppressed
from ninjax.records.events import Cause
from ninjax.side.faint_effects import commit_hp_change
from ninjax.side.item_effects import after_hp_change, consume
from ninjax.side.state import BattleState


Array = jax.Array


def _damage_fraction_for_player(i, s, *, fractions):
    """Damage fraction for player."""
    return take_damage_percent(s, i, fractions[i])


def take_damage_value(state: BattleState, defender_idx: int, damage: Array, is_attack_damage, source=-1,
                      *, attack_defender_ability=None, activate_items=True, source_slot=None) -> BattleState:
    """Apply signed damage, with negative amounts healing the active Pokémon.

    Attack damage must already include all calculation modifiers. Callers
    passing Python False use the indirect path. An array flag remains
    dynamic under JIT and gates attack protections at runtime.
    The hit can supply a move-scoped ability and defer reactive items until
    after a healing restriction has had a chance to apply. A delayed hit can
    supply its source's party slot for faint attribution.
    """
    if is_attack_damage is False:
        return apply_indirect_hp_change(state, defender_idx, damage, source)
    if attack_defender_ability is None:
        attack_defender_ability = state.ability[defender_idx]
    return _apply_attack_hp_change(state, defender_idx, damage, is_attack_damage, source,
                                   attack_defender_ability, activate_items, source_slot)


def _active_hp_fields(state, player):
    """Read the active slot and the HP fields used by both damage paths."""
    slot = state.active_index[player, 0]
    return slot, state.team.current_hp[player, slot], state.active_stats(player)[0]


def _indirect_cause(state):
    """Keep indirect effects distinct from the move that initiated them."""
    return jnp.where(state.event_context.cause == Cause.MOVE, Cause.INDIRECT, state.event_context.cause)


def indirect_damage_allowed(state, player):
    """Read Magic Guard for damage effects that can be prevented."""
    return state.ability[player, 0] != AbilityEnum.MAGIC_GUARD


@jax.jit
def apply_indirect_hp_change(state, player, damage, source=-1):
    """Apply indirect damage or recovery subject to their separate protections."""
    amount = jnp.asarray(damage).reshape(())
    blocked = ((amount < 0) & (state.volatile_status.restrictions.heal_block_turns[player, 0] > 0)) | (
        (amount > 0) & ~indirect_damage_allowed(state, player))
    return jax.lax.cond(blocked, _keep_hp_state, _commit_indirect_hp_change, state, player, damage, source)


def pay_hp_cost(state, player, damage, source=-1):
    """Pay an explicit HP cost or direct recoil regardless of Magic Guard."""
    return _commit_indirect_hp_change(state, player, damage, source, run_damage=False)


def _record_gluttony_damage(state, player, damage_event):
    """Restore Gluttony's threshold after a damage event ends the Gas delay."""
    v = state.volatile_status
    ability = v.ability_state
    reset = damage_event & (state.ability[player, 0] == AbilityEnum.GLUTTONY)
    return state.replace(volatile_status=v.replace(ability_state=ability.replace(
        gluttony_gas_ended=ability.gluttony_gas_ended.at[player, 0].set(
            ability.gluttony_gas_ended[player, 0] & ~reset))))


@jax.jit
def _commit_indirect_hp_change(state, player, damage, source=-1, run_damage=True):
    """Commit an allowed indirect HP change with item and faint reactions."""
    _, old_hp, max_hp = _active_hp_fields(state, player)
    # HP changes truncate fractional damage toward zero before clamping.
    damage = jnp.asarray(damage, dtype=old_hp.dtype)
    new_hp = jax.lax.clamp(0, old_hp - damage, max_hp.reshape(()))
    damage_event = jnp.asarray(run_damage) & (damage.reshape(()) > 0) & (old_hp[0] > 0)
    state = _record_gluttony_damage(state, player, damage_event)
    state = commit_hp_change(state, player, old_hp, new_hp, max_hp, source, _indirect_cause(state))
    return after_hp_change(state, player)


@jax.jit
def _apply_attack_hp_change(state, player, damage, attack, source, ability, activate_items, source_slot=None):
    """Apply attack protections, commit HP and check reactive items."""
    slot, old_hp, max_hp = _active_hp_fields(state, player)
    item = state.team.item[player, slot]
    full = old_hp == max_hp
    damage = jnp.where(jnp.logical_not(attack) & (damage > 0) & ~indirect_damage_allowed(state, player), 0, damage)
    # Damage modifiers, including Multiscale, are resolved before HP commits.
    new_hp = jax.lax.clamp(0, old_hp - damage, max_hp.reshape(()))
    lethal = attack & (old_hp > 0) & (damage > 0) & (new_hp == 0)
    v = state.volatile_status
    endured = lethal & (v.protection.protection_kind[player, 0] == ProtectionKind.ENDURE)
    protected_ko = full & lethal & ~endured
    sturdy = protected_ko & (ability == AbilityEnum.STURDY)
    sash_active = (item == ItemEnum.FOCUS_SASH) & ~item_is_suppressed(
        state.ability[player, 0], state.magic_room_duration, v.embargo_turns[player, 0])
    sash = protected_ko & sash_active & ~sturdy
    new_hp = jnp.maximum(new_hp, (endured | sturdy | sash).astype(new_hp.dtype))
    state = consume(state, player, sash)
    amount = jnp.asarray(damage).reshape(())
    # A real attack's zero-loss hit still dispatches the Damage event.
    damage_event = (old_hp[0] > 0) & ((jnp.asarray(attack) & (amount >= 0)) |
                                     (~jnp.asarray(attack) & (amount > 0)))
    state = _record_gluttony_damage(state, player, damage_event)
    state = commit_hp_change(state, player, old_hp, new_hp, max_hp, source,
                             jnp.where(attack, Cause.MOVE, _indirect_cause(state)), attack, source_slot)
    return jax.lax.cond(activate_items, after_hp_change, _keep_hp_state, state, player)


def _apply_percent_hp_change(state, player, percent):
    """Convert a signed HP fraction to an indirect HP change."""
    amount = state.active_stats(player)[0] * percent
    damage = (jnp.sign(amount) * jnp.maximum(1, jnp.floor(jnp.abs(amount)))).astype(jnp.int32)
    return _commit_indirect_hp_change(state, player, damage)


def _keep_hp_state(state, *unused):
    """Preserve state when Heal Block prevents the recovery attempt."""
    return state


def take_damage_percent(state: BattleState, defender_idx, percent: chex.Array, cause=None) -> BattleState:
    """Apply a signed fraction of max HP as indirect damage or healing.

    Heal Block skips negative fractions before HP changes or item reactions.
    Nonzero fractions use at least one HP after rounding the magnitude down.
    An array of indices invokes a fixed JAX loop over both sides, sharing the
    HP-update graph instead of expanding it twice during compilation.
    """
    if cause is not None:
        original_cause = state.event_context.cause
        state = take_damage_percent(state.replace(event_context=state.event_context.replace(cause=jnp.int32(cause))), defender_idx, percent)
        return state.replace(event_context=state.event_context.replace(cause=original_cause))
    if jnp.ndim(defender_idx) > 0:
        fractions = jnp.broadcast_to(percent, (2, 1))
        return jax.lax.fori_loop(0, 2,
            partial(_damage_fraction_for_player, fractions=fractions), state)
    fraction = jnp.asarray(percent).reshape(())
    blocked = ((fraction < 0) & (state.volatile_status.restrictions.heal_block_turns[defender_idx, 0] > 0)) | (
        (fraction > 0) & ~indirect_damage_allowed(state, defender_idx))
    return jax.lax.cond(blocked, _keep_hp_state, _apply_percent_hp_change,
                        state, defender_idx, percent)
