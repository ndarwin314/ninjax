"""Source-linked Attract and Cute Charm application."""
import jax
import jax.numpy as jnp
from jax import random

from ninjax.enums.abilities import AbilityEnum as A
from ninjax.knowledge import remember_ability
from ninjax.records.events import EventKind, emit
from ninjax.side.item_effects import mental_herb
from ninjax.side.queries import contact_reactions_allowed


def apply_infatuation(state, target, source, *, target_ability=None, enabled=True, ability=A.NONE):
    """Apply an opposing gender-compatible attraction and run the item update.

    The source party slot makes the condition expire when its owner leaves.
    """
    defender = state.ability[target, 0] if target_ability is None else jnp.asarray(target_ability).reshape(())
    genders = state.active_field('gender')[:, 0]
    compatible = (genders[target] != 0) & (genders[source] != 0) & (genders[target] != genders[source])
    source_slot = state.active_index[source, 0]
    current = state.volatile_status.infatuation_source_slot[target, 0]
    eligible = (jnp.asarray(enabled).reshape(()) & compatible & (target != source) & (current < 0) &
                (state.active_field('current_hp', target)[0] > 0) &
                ((state.active_field('current_hp', source)[0] > 0) | (ability == A.CUTE_CHARM)) &
                (defender != A.OBLIVIOUS) & (defender != A.AROMA_VEIL))
    v = state.volatile_status
    state = state.replace(volatile_status=v.replace(
        infatuation_source_slot=v.infatuation_source_slot.at[target, 0].set(jnp.where(eligible, source_slot, current))))
    state = remember_ability(state, source, ability, eligible & (ability != A.NONE))
    state = emit(state, EventKind.CONDITION, target, detail=213, before=0, after=1, enabled=eligible)
    return mental_herb(state, target, enabled=eligible), eligible


def _roll_cute_charm(key, state, attacker):
    """Roll Cute Charm once after a qualifying contact hit."""
    key, subkey = random.split(key)
    state, _ = apply_infatuation(state, attacker, 1 - attacker,
                                enabled=random.uniform(subkey) < .3, ability=A.CUTE_CHARM)
    return key, state


def _skip_cute_charm(key, state, attacker):
    """Keep the key when no contact ability callback runs."""
    return key, state


def apply_cute_charm(key, state, attacker):
    """Run Cute Charm's contact roll with the attacker's contact protections."""
    defender = 1 - attacker
    item = state.effective_item(attacker)[0]
    eligible = ((state.ability[defender, 0] == A.CUTE_CHARM) &
                contact_reactions_allowed(state.ability[attacker, 0], item))
    return jax.lax.cond(eligible, _roll_cute_charm, _skip_cute_charm, key, state, attacker)
