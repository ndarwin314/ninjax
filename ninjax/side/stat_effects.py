"""Opposing stat reductions and their represented ability reactions."""
from functools import partial

import jax
import jax.numpy as jnp

from ninjax.calculations.stats import StatBoosts
from ninjax.enums.abilities import AbilityEnum as A, AbilityEnum
from ninjax.enums.pokemon import StatEnum
from ninjax.knowledge import remember_ability
from ninjax.records.events import Cause, EventKind, emit
from ninjax.records.pending import commit_pending, empty_pending
from ninjax.side.queries import flower_veil_protects
from ninjax.side.state import BattleState
from ninjax.side.updates import add_boosts, boost_delta, remember_stat_drop, remember_stat_raise, set_boosts, write_normal_boosts


def _apply_opposing_drop_boost(s, *, player, stat, lowered_count):
    """Apply opposing drop boost."""
    return add_boosts(s, player, stat, 2*lowered_count)


def _identity(s, *unused):
    """Keep state unchanged while accepting either conditional branch's operands."""
    return s


def opposing_drop_response(state, player, lowered_count):
    """React to actual opposing stage reductions, including accuracy/evasion."""

    ability = state.ability[player, 0]
    stat = jnp.where(ability == AbilityEnum.DEFIANT, StatEnum.ATTACK, StatEnum.SPECIAL_ATTACK)
    eligible = ((ability == AbilityEnum.DEFIANT) | (ability == AbilityEnum.COMPETITIVE)) & (lowered_count > 0)
    return jax.lax.cond(eligible, partial(_apply_opposing_drop_boost, player=player, stat=stat, lowered_count=lowered_count), _identity, state)


def reduce_boosts(state: BattleState, side_idx, idx, val, bounceable=False, *, target_ability=None,
                  source=None) -> BattleState:
    """Apply an opposing normal-stat drop through the shared reaction path."""
    return stages(state, side_idx, idx, -val, True, target_ability=target_ability, source=source,
                  reflectable=bounceable)


def conditional_reduce_boosts(state: BattleState, side_idx, cond, idx, val, bounceable,
                              *, target_ability=None, source=None) -> BattleState:
    """Reduce stages when the scalar JAX predicate ``cond`` is true."""
    return jax.lax.cond(jnp.asarray(cond).reshape(()),
                        partial(reduce_boosts, target_ability=target_ability, source=source),
                        _identity,
                        state, side_idx, idx, val, bounceable)


def _unchanged_stages(state, *unused):
    """Keep state unchanged for an unused stage-vector entry."""
    return state


def _eligible_delta(state, player, stat, amount, opposing, ability):
    """Transform the delta before testing protections against opposing drops."""
    delta = boost_delta(ability, amount)
    mist = (state.side_conditions.mist[player, 0] > 0) & (state.ability[1-player, 0] != A.INFILTRATOR)
    immune = (mist | (ability == A.CLEAR_BODY) | (ability == A.FULL_METAL_BODY) |
              ((ability == A.BIG_PECKS) & (stat == StatEnum.DEFENSE)) |
              (((ability == A.KEEN_EYE) | (ability == A.MINDS_EYE)) & (stat == 6)) |
              flower_veil_protects(ability, state.effective_types(player, include_added=True)))
    return jnp.where(opposing & (delta < 0) & immune, 0, delta)


def _ordinary_stage(state, player, stat, amount, opposing):
    """Record normal stages and react to actual opposing reductions."""
    old = state.boosts.normal_boosts[player]
    state = write_normal_boosts(state, player, stat, amount)
    lowered = jnp.sum(state.boosts.normal_boosts[player] < old)
    return opposing_drop_response(state, player, jnp.where(opposing, lowered, 0))


def _accuracy_stage(state, player, stat, amount, opposing):
    """Apply accuracy/evasion stages in their separate two-column array."""
    old = state.boosts.acc_boosts[player]
    state = set_boosts(state, player, StatBoosts(normal_boosts=state.boosts.normal_boosts[player],
        acc_boosts=state.boosts.acc_boosts[player].at[stat-6].add(amount)))

    lowered = jnp.any(state.boosts.acc_boosts[player] < old)
    state = remember_stat_raise(state, player, jnp.any(state.boosts.acc_boosts[player] > old))
    state = remember_stat_drop(state, player, lowered)
    return opposing_drop_response(state, player, (opposing & lowered).astype(jnp.int32))


def _valid_stage(state, player, stat, amount, opposing, ability, source, reflectable):
    """Route Mirror Armor through the same stage write without recursive reflection."""
    context = state.event_context
    other = jnp.clip(source, 0, 1)
    level = jnp.where(stat <= 5, state.boosts.normal_boosts[player, jnp.minimum(stat, 5)],
                      state.boosts.acc_boosts[player, jnp.clip(stat - 6, 0, 1)])
    reflects = reflectable & opposing & (ability == A.MIRROR_ARMOR) & (amount < 0) & (level > -6) & (
        source >= 0) & (source < 2) & (source != player)
    reply = reflects & (state.active_field('current_hp', other)[0] > 0)
    state = state.replace(event_context=context.replace(source=jnp.where(reply, player, source),
        cause=jnp.where(reply, Cause.OTHER, context.cause), move_id=jnp.where(reply, 0, context.move_id)))
    state = emit(remember_ability(state, player, A.MIRROR_ARMOR, reply), EventKind.ABILITY,
                 player, detail=A.MIRROR_ARMOR, enabled=reply)
    recipient = jnp.where(reply, other, player)
    recipient_ability = jnp.where(reply, state.ability[other, 0], ability)
    delta = _eligible_delta(state, recipient, stat, jnp.where(reflects & ~reply, 0, amount),
                            opposing, recipient_ability)
    state = jax.lax.cond(stat <= 5, _ordinary_stage, _accuracy_stage,
                         state, recipient, stat, delta, opposing)
    return state.replace(event_context=context)


def stages(state, player, stat, amount, opposing=False, *, target_ability=None, source=None, reflectable=True):
    """Apply one stat change, invoking opposing-drop abilities only on drops."""
    ability = state.ability[player, 0] if target_ability is None else target_ability
    source = state.event_context.source if source is None else jnp.asarray(source, jnp.int32)
    return jax.lax.cond((amount != 0) & (stat >= 1) & (stat <= 7),
                        _valid_stage, _unchanged_stages, state, player, stat, amount, opposing, ability, source,
                        reflectable)


def stat_changes(state, player, indices, amounts, opposing=False, *, target_ability=None, source=None):
    """Apply a padded stage vector with an optional move-scoped target ability."""
    indices = jnp.asarray(indices, jnp.int32)
    amounts = jnp.asarray(amounts, jnp.int32)
    ability = state.ability[player, 0] if target_ability is None else target_ability
    source = state.event_context.source if source is None else jnp.asarray(source, jnp.int32)
    history = state.events
    # Each entry can reveal Mirror Armor, change one stage, and trigger an
    # opposing-drop boost. A self change only writes the changed stage.
    rows_per_change = 1 if opposing is False else 3
    capacity = max(1, min(history.data.shape[0], rows_per_change * indices.shape[0]))
    state = state.replace(events=empty_pending(capacity))
    apply = partial(_apply_stat_change, player=player, opposing=opposing, ability=ability, source=source)
    state, _ = jax.lax.scan(apply, state, (indices, amounts))
    return state.replace(events=commit_pending(history, state.events))


def _apply_stat_change(state, change, *, player, opposing, ability, source):
    """Apply one padded entry in order using the preceding stage values."""
    state = stages(state, player, change[0], change[1], opposing, target_ability=ability, source=source)
    return state, None
