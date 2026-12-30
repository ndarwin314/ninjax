"""Item-stealing ability reactions at the move-level hit checkpoint."""
from functools import partial

import jax
import jax.numpy as jnp

from ninjax.enums.abilities import AbilityEnum as A
from ninjax.enums.items import ItemEnum as I
from ninjax.knowledge import remember_ability
from ninjax.records.events import EventKind, emit
from ninjax.records.hits import HitOutcome, HitRecipient
from ninjax.side.item_effects import steal_item


def _keep_state(state):
    """Preserve state when an ability cannot attempt theft."""
    return state


def _steal_and_reveal(state, *, recipient, holder, ability):
    """Transfer a valid held item and reveal the ability only on success."""
    before = state.active_field('item', holder)[0]
    state = steal_item(state, recipient, holder, buffered=False)
    transferred = (before != I.NONE) & (state.active_field('item', holder)[0] == I.NONE)
    state = remember_ability(state, recipient, ability, transferred)
    previous = state.event_context
    state = state.replace(event_context=previous.replace(source=jnp.asarray(recipient, jnp.int32)))
    state = emit(state, EventKind.ABILITY, recipient, detail=ability, enabled=transferred)
    return state.replace(event_context=previous)


def pickpocket_after_move(state, attacker, move, *, enabled=True):
    """Steal after a contact hit reaches an eligible, remaining defender."""
    target = 1 - attacker
    history = state.hit_results[:]
    reached = jnp.any((history.outcome == HitOutcome.HIT) & (history.recipient == HitRecipient.POKEMON))
    alive = (state.active_field('current_hp', target)[0] > 0) & (state.active_field('current_hp', attacker)[0] > 0)
    bench = jnp.any(state.roster[target] & (state.team.current_hp[target, :, 0] > 0) &
                    (jnp.arange(6) != state.active_index[target, 0]))
    dragging = (((move.identifier[0] == 525) | (move.identifier[0] == 509)) & alive & bench &
                (state.volatile_status.residuals.ingrain[target, 0] == 0))
    applies = (jnp.asarray(enabled) & reached & move.contact[0] &
               (state.ability[attacker, 0] != A.LONG_REACH) &
               (state.ability[target, 0] == A.PICKPOCKET) & ~dragging)
    return jax.lax.cond(applies, partial(_steal_and_reveal, recipient=target, holder=attacker,
                                        ability=A.PICKPOCKET), _keep_state, state)


def magician_after_move(state, attacker, move, *, enabled=True):
    """Steal from any opposing hit target after a damaging move."""
    target = 1 - attacker
    history = state.hit_results[:]
    reached = jnp.any((history.outcome == HitOutcome.HIT) & (history.recipient != HitRecipient.NONE))
    applies = (jnp.asarray(enabled) & reached & (state.ability[attacker, 0] == A.MAGICIAN) &
               (move.identifier[0] != 374))
    return jax.lax.cond(applies, partial(_steal_and_reveal, recipient=attacker, holder=target,
                                        ability=A.MAGICIAN), _keep_state, state)
