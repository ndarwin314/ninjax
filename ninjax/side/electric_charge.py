"""Charge's switch-cleared Electric power effect."""
import jax.numpy as jnp

from ninjax.enums.abilities import AbilityEnum
from ninjax.enums.pokemon import Type
from ninjax.knowledge import remember_ability
from ninjax.records.events import EventKind, emit


def set_electric_charge(state, player, enabled=True, ability=AbilityEnum.NONE):
    """Start or restart Charge and announce the ability that supplied it."""
    enabled = jnp.asarray(enabled).reshape(()) & (state.active_field('current_hp', player)[0] > 0)
    v = state.volatile_status
    state = state.replace(volatile_status=v.replace(
        electric_charge=v.electric_charge.at[player, 0].set(v.electric_charge[player, 0] | enabled)))
    state = remember_ability(state, player, ability, enabled & (ability != AbilityEnum.NONE))
    state = emit(state, EventKind.CONDITION, player, detail=268, before=0, after=1, enabled=enabled)
    return state


def consume_electric_charge(state, player, move, enabled=True):
    """End Charge when an Electric move other than Charge finishes or aborts."""
    v = state.volatile_status
    active = v.electric_charge[player, 0]
    consumed = (active & jnp.asarray(enabled).reshape(()) &
                (move.type[0] == Type.ELECTRIC) & (move.identifier[0] != 268))
    state = state.replace(volatile_status=v.replace(
        electric_charge=v.electric_charge.at[player, 0].set(active & ~consumed)))
    return emit(state, EventKind.CONDITION, player, detail=268, before=1, after=0, enabled=consumed)
