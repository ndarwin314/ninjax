"""Singles Illusion appearance lifecycle, independent of combat identity."""
import jax.numpy as jnp

from ninjax.enums.abilities import AbilityEnum
from ninjax.records.events import EventKind, emit


def apparent_slot(state, player):
    """Return the publicly presented party slot for one active player."""
    disguise = state.illusion_slot[player]
    return jnp.where(disguise >= 0, disguise, state.active_index[player, 0])


def switch_party_order(state, player, incoming_slot):
    """Swap the incoming team slot with the active position in party order."""
    order = state.party_order[player]
    position = jnp.argmax(order == incoming_slot)
    previous_lead = order[0]
    order = order.at[0].set(incoming_slot).at[position].set(previous_lead)
    return state.replace(party_order=state.party_order.at[player].set(order))


def start_illusion(state, player):
    """Choose the last living, participating teammate for a fresh entry."""
    actual = state.active_index[player, 0]
    order = state.party_order[player]
    eligible = state.roster[player, order] & (state.team.current_hp[player, order, 0] > 0)
    eligible &= order != actual
    position = jnp.max(jnp.where(eligible, jnp.arange(6), -1))
    disguise = jnp.where(position >= 0, order[jnp.maximum(position, 0)], -1)
    # Gen 9 does not copy these identities while already Terastallized.
    species = state.team.species[player, jnp.maximum(disguise, 0), 0]
    forbidden = state.active_field('is_terastallized', player)[0] & (
        (species == 1017) | (species == 1024))
    disguise = jnp.where(forbidden, -1, disguise)
    active = (state.ability[player, 0] == AbilityEnum.ILLUSION) & (disguise >= 0)
    return state.replace(illusion_slot=state.illusion_slot.at[player].set(jnp.where(active, disguise, -1)),
        illusion_move_ids=state.illusion_move_ids.at[player].set(0))


def break_illusion(state, player):
    """Reveal the active Pokémon and associate its observed moves with it."""
    active = state.illusion_slot[player] >= 0
    slot = state.active_index[player, 0]
    observed = state.illusion_move_ids[player]
    moves = state.public_move_ids[player, slot]
    state = state.replace(
        illusion_slot=state.illusion_slot.at[player].set(-1),
        illusion_move_ids=state.illusion_move_ids.at[player].set(0),
        public_move_ids=state.public_move_ids.at[player, slot].set(jnp.where(active & (observed != 0), observed, moves)),
        illusion_broken=state.illusion_broken.at[player, slot].set(
            state.illusion_broken[player, slot] | active),
        known_abilities=state.known_abilities.at[player, slot].set(
            jnp.where(active, AbilityEnum.ILLUSION, state.known_abilities[player, slot])))
    return emit(state, EventKind.ABILITY, player, detail=AbilityEnum.ILLUSION, enabled=active)


def record_public_moves(state, player, slot, ids, known, disguised):
    """Associate revealed moves with the actual slot once its identity is public."""
    real = state.public_move_ids[player, slot]
    apparent = state.illusion_move_ids[player]
    return state.replace(
        public_move_ids=state.public_move_ids.at[player, slot].set(jnp.where(known & ~disguised, ids, real)),
        illusion_move_ids=state.illusion_move_ids.at[player].set(jnp.where(known & disguised, ids, apparent)))
