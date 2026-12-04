"""Immutable leaf and stage writes without reactive item or ability hooks."""
from functools import partial

import jax
import jax.numpy as jnp

from ninjax.calculations.stats import StatBoosts
from ninjax.enums.abilities import AbilityEnum
from ninjax.pokemon import Pokemon
from ninjax.records.events import EventKind, emit
from ninjax.side.state import BattleState, VolatileStatus


def _reset_volatile_row(value, default, *, side_idx):
    """Reset one side to the field's default, including sentinel values."""
    return value.at[side_idx].set(default[side_idx])


def _record_boost(stat, carry):
    """Record a changed stage while carrying loop-invariant event values."""
    state, old, new, side_idx = carry
    a, b = old[stat], new[stat]
    return emit(state, EventKind.BOOST, side_idx, stat, a, b, enabled=a != b), old, new, side_idx


def _unchanged_boost_state(state, *unused):
    """Keep state unchanged when a conditional boost does not apply."""
    return state


def set_boosts(state: BattleState, side_idx, new_boosts):
    """Replace one side's stat-stage record and return the updated state."""
    old = jnp.concatenate((state.boosts.normal_boosts[side_idx], state.boosts.acc_boosts[side_idx]))
    new_boosts = state.boosts.replace_row(side_idx, new_boosts)
    state = state.replace(boosts=new_boosts)
    new = jnp.concatenate((new_boosts.normal_boosts[side_idx], new_boosts.acc_boosts[side_idx]))
    return jax.lax.fori_loop(0, 8, _record_boost, (state, old, new, side_idx))[0]


def clear_boosts(state: BattleState, side_idx) -> BattleState:
    """Reset one side's normal and accuracy/evasion stages."""
    return set_boosts(state, side_idx, StatBoosts())


def boost_delta(ability, amount):
    """Apply Contrary and Simple before the stage change is checked or capped."""
    factor = jnp.where(ability == AbilityEnum.CONTRARY, -1, jnp.where(ability == AbilityEnum.SIMPLE, 2, 1))
    return jnp.asarray(amount) * factor


def write_normal_boosts(state: BattleState, side_idx, idx, val) -> BattleState:
    """Add an already resolved stage delta and record any actual reduction."""
    idx = jnp.asarray(idx)
    val = jnp.asarray(val)
    if idx.ndim == 0:
        val = val.reshape(())
    old = state.boosts.normal_boosts[side_idx]
    new = StatBoosts(normal_boosts=old.at[idx].add(val), acc_boosts=state.boosts.acc_boosts[side_idx])
    state = set_boosts(state, side_idx, new)
    state = remember_stat_raise(state, side_idx, jnp.any(new.normal_boosts > old))
    return remember_stat_drop(state, side_idx, jnp.any(new.normal_boosts < old))


def add_boosts(state: BattleState, side_idx, idx, val) -> BattleState:
    """Add normal stat stages using the holder's effective Contrary or Simple."""
    return write_normal_boosts(state, side_idx, idx, boost_delta(state.ability[side_idx, 0], val))


def remember_stat_drop(state, player, lowered):
    """Track an actual stage loss for Lash Out until the Pokémon departs."""
    slot = state.active_index[player, 0]
    history = state.damage_history
    lowered = history.stats_lowered_this_turn[player, slot] | lowered
    return state.replace(damage_history=history.replace(
        stats_lowered_this_turn=history.stats_lowered_this_turn.at[player, slot].set(lowered)))


def remember_stat_raise(state, player, raised):
    """Track an actual boost until the active Pokémon departs or the turn ends."""
    slot = state.active_index[player, 0]
    history = state.damage_history
    raised = history.stats_raised_this_turn[player, slot] | raised
    return state.replace(damage_history=history.replace(
        stats_raised_this_turn=history.stats_raised_this_turn.at[player, slot].set(raised)))


def conditional_set_boosts(state: BattleState, side_idx, new_boosts, cond):
    """Set stages when the scalar JAX predicate ``cond`` is true."""
    return jax.lax.cond(jnp.asarray(cond).reshape(()), set_boosts,
                        _unchanged_boost_state,
                        state, side_idx, new_boosts)


def conditional_add_boosts(state: BattleState, side_idx, cond, idx, val) -> BattleState:
    """Add stages when the scalar JAX predicate ``cond`` is true."""
    return jax.lax.cond(jnp.asarray(cond).reshape(()), add_boosts,
                        _unchanged_boost_state,
                        state, side_idx, idx, val)


@jax.jit
def update_active(state: BattleState, side_idx, new_mon: Pokemon) -> BattleState:
    """Write a modified active Pokémon back into its team's current slot."""
    # Index only the needed leaves, rather than constructing a complete side
    # view and gathering every active Pokémon field on every update.
    slot = state.active_index[side_idx]
    new_team = state.team.replace_row((side_idx, slot), new_mon)
    old = state.team.status[side_idx, state.active_index[side_idx, 0], 0]
    state = state.replace(team=new_team)
    return emit(state, EventKind.STATUS, side_idx, before=old, after=new_mon.status[0], enabled=old != new_mon.status[0])


@jax.jit
def update_active_fields(state: BattleState, side_idx, **updates) -> BattleState:
    """Write named active array fields without scattering unrelated team data.

    Keyword names are static PyTree structure; values remain dynamic arrays.
    This is for local HP, status, item and type mutations. Full Pokémon
    replacement, including move/stat trees, still uses ``update_active``.
    """
    slot = state.active_index[side_idx, 0]
    fields = {name: getattr(state.team, name).at[side_idx, slot].set(
                  jnp.asarray(value, getattr(state.team, name).dtype))
              for name, value in updates.items()}
    old_status = state.team.status[side_idx, slot, 0]
    state = state.replace(team=state.team.replace(**fields))
    if 'status' in updates:
        new_status = state.team.status[side_idx, slot, 0]
        state = emit(state, EventKind.STATUS, side_idx, before=old_status,
                     after=new_status, enabled=old_status != new_status)
    return state


def clear_volatile_status(state: BattleState, side_idx) -> BattleState:
    """Reset all represented switch-cleared effects for one active side."""
    volatile = jax.tree.map(partial(_reset_volatile_row, side_idx=side_idx),
                            state.volatile_status, VolatileStatus())
    return state.replace(volatile_status=volatile)
