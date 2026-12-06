"""Team-wide status curing for Heal Bell in singles."""
from functools import partial

import jax
import jax.numpy as jnp

from ninjax.enums.pokemon import Status
from ninjax.records.events import EventKind, emit
from ninjax.records.hits import HitOutcome, record_hit


def _record_cure(slot, state, *, player, previous, cured):
    """Publish each cure with the party slot receiving it."""
    active_index = state.active_index
    illusion_slot = state.illusion_slot
    is_active = slot == active_index[player, 0]
    # Events normally address active positions. Temporarily select a benched
    # party slot so its cure carries the correct public slot without borrowing
    # the active Pokémon's Illusion identity.
    selected = active_index.at[player, 0].set(slot)
    illusion = illusion_slot.at[player].set(jnp.where(is_active, illusion_slot[player], -1))
    state = state.replace(active_index=selected, illusion_slot=illusion)
    state = emit(state, EventKind.STATUS, player, before=previous[slot], after=Status.NONE,
                 enabled=cured[slot])
    return state.replace(active_index=active_index, illusion_slot=illusion_slot)


def _record_failure(state, player):
    """Mark Heal Bell as failed when it cured no party member."""
    return record_hit(state, 0, player, HitOutcome.FAILED)


def _keep_state(state):
    """Keep a successful status cure unchanged."""
    return state


def heal_bell(state, player):
    """Cure major status from living participating teammates, including the user.

    In singles, each teammate other than the user is benched, where Soundproof
    and Good as Gold are inactive. A user's own ability does not block the move.
    """
    team = state.team
    status = team.status[player, :, 0]
    cured = (status != Status.NONE) & (team.current_hp[player, :, 0] > 0) & state.roster[player]
    updated_status = jnp.where(cured, Status.NONE, status)
    updated_sleep = jnp.where(cured, 0, team.sleep_counter[player, :, 0])
    team = team.replace(status=team.status.at[player, :, 0].set(updated_status),
                        sleep_counter=team.sleep_counter.at[player, :, 0].set(updated_sleep))
    active = state.active_index[player, 0]
    toxic = state.toxic_counter.at[player, 0].set(jnp.where(cured[active], 0, state.toxic_counter[player, 0]))
    provenance = state.sleep_from_self.at[player].set(state.sleep_from_self[player] & ~cured)
    state = state.replace(team=team, toxic_counter=toxic, sleep_from_self=provenance)
    state = jax.lax.fori_loop(0, 6, partial(_record_cure, player=player, previous=status, cured=cured), state)
    return jax.lax.cond(jnp.any(cured), _keep_state,
                        partial(_record_failure, player=player), state)
