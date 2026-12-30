"""Research-only staged secondary-effect candidates for Phase 6A.

All inputs have a leading lane dimension.  S1 applies the first triggered slot
at full width and compacts each continuation.  S2 compacts every triggered
slot.  The fixed compact capacity is static at tracing time; an over-capacity
slot uses the full-width path.  Timing callers must include the entire function
and synchronize its result, since gathering and scattering are part of the
candidate's cost.
"""
from functools import partial

import jax
import jax.numpy as jnp

from ninjax.enums.abilities import AbilityEnum
from ninjax.enums.items import ItemEnum
from ninjax.enums.moves import HitRule, MoveFlags, SecondaryEffectType
from ninjax.enums.pokemon import StatEnum, Status
from ninjax.moves.effects import (
    _apply_secondary_slot,
    _apply_user_secondary,
    _roll_exclusive_secondary,
    _roll_independent_secondary,
    _secondary_confusion,
    _secondary_status,
    _unchanged_secondary,
    kings_rock_flinch,
    secondary_effects,
)
from ninjax.side.queries import ability_against_move
from ninjax.side.stat_effects import stat_changes
from ninjax.moves.hit_resolution import resolve_damaging_hit
from ninjax.moves.multi_hit import _can_continue_hit_loop
from tools.benchmark_staged_step import stage_of
from tools.phase_six_damage import initialize_hit_sequence


_before_secondary = stage_of(
    resolve_damaging_hit, "before_secondary", "key, state, attacker_idx, move, hit_index, scalar_stats=False",
    "active = state.combat_active",
    "key, state = jax.lax.cond(\n        ~intercepted | jnp.any(move.secondaries.user_stages",
    "    return key, state, attacker_idx, move, ~intercepted, target_raised\n",
)


def _first_hit_input(key, state, player, move, eligible):
    """Recreate the live first-hit operands just before its secondary callback."""
    key, state, hits, index, target, _, beat_up, contributors, _ = initialize_hit_sequence(
        key, state, player, move)
    can_attempt = _can_continue_hit_loop((index, (key, state, hits)), attacker_idx=player,
                                         target_hits=target, single=(move.hit_rule[0] == HitRule.SINGLE) & ~beat_up,
                                         hit_loop_eligible=eligible)
    attack = state.team.stat_table.base_stats[player, contributors[0], StatEnum.ATTACK]
    move = move.replace(base_power=jnp.where(beat_up, 5 + attack // 10, move.base_power))
    data = _before_secondary(key, state, player, move, index)
    calls_secondary = data[4] | jnp.any(move.secondaries.user_stages != 0)
    return data, can_attempt & calls_secondary


def first_hit_inputs(route, eligible):
    """Capture actual first-hit secondary inputs and their active-lane mask."""
    return jax.vmap(_first_hit_input)(*route, eligible)


def _prepare_lane(key, state, player, move, reached_target, target_raised):
    """Roll slots and snapshot eligibility exactly as the production path does."""
    key, roll_key = jax.random.split(key)
    target = 1 - player
    ability = ability_against_move(state, target, move)[0]
    suppressed = (move.move_flags[0] & MoveFlags.SHEER_FORCE_BOOST) != 0
    chances = (move.secondaries.probabilities *
               jnp.where(state.ability[player, 0] == AbilityEnum.SERENE_GRACE, 2., 1.) *
               ~suppressed)
    triggered = jax.lax.cond(move.secondaries.mode[0] == SecondaryEffectType.EXCLUSIVE,
                             _roll_exclusive_secondary, _roll_independent_secondary,
                             roll_key, chances)
    first, second, third = triggered
    count = jnp.int32(first) + jnp.int32(second) + jnp.int32(third)
    slots = jnp.stack((jnp.where(first, 0, jnp.where(second, 1, 2)),
                       jnp.where(first & second, 1, 2), jnp.int32(2)))
    target_allowed = (reached_target & (ability != AbilityEnum.SHIELD_DUST) &
                      (state.effective_item(target)[0] != ItemEnum.COVERT_CLOAK) &
                      (state.active_field('current_hp', target)[0] > 0))
    return key, ability, slots, count, target_allowed, triggered


def _apply_lane(key, state, player, move, ability, slots, count,
                target_allowed, target_raised, cursor, *, common=False):
    """Apply one packed slot if the lane has that many successful rolls."""
    apply = partial(_common_slot if common else _apply_secondary_slot, cursor, slots=slots, player=player,
                    target=1 - player, target_allowed=target_allowed, move=move,
                    ability=ability, target_raised=target_raised)
    return jax.lax.cond(count > cursor, apply, _unchanged, (key, state))


def _unchanged(carry):
    """Preserve a lane without a successful slot at the current cursor."""
    return carry


def _full_slot(carry, context, cursor, *, common=False):
    """Run one packed slot over the original batch."""
    key, state = carry
    player, move, ability, slots, count, allowed, raised = context
    return jax.vmap(partial(_apply_lane, common=common), in_axes=(0, 0, 0, 0, 0, 0, 0, 0, 0, None))(
        key, state, player, move, ability, slots, count, allowed, raised, cursor)


def _compact_slot(carry, context, cursor, capacity):
    """Gather eligible lanes and restore outputs or use the full-width fallback."""
    count = context[4]
    width = count.shape[0]
    eligible = count > cursor
    indices = jnp.nonzero(eligible, size=capacity, fill_value=width)[0]
    gather_indices = jnp.minimum(indices, width - 1)

    def compact(operands):
        """Run a fixed-size packed batch and discard padded scatter indices."""
        original, slot_context = operands
        packed = jax.tree.map(lambda value: value[gather_indices], (original, slot_context))
        updated = _full_slot(packed[0], packed[1], cursor)
        return jax.tree.map(lambda value, result: value.at[indices].set(result, mode='drop'),
                            original, updated)

    def full(operands):
        """Retain every lane when fixed compact capacity is insufficient."""
        original, slot_context = operands
        return _full_slot(original, slot_context, cursor)

    live = jnp.sum(eligible)
    return jax.lax.cond(live > 0, partial(jax.lax.cond, live <= capacity, compact, full),
                        lambda operands: operands[0], (carry, context))


def _secondary_step(cursor, carry, *, context, capacity, split):
    """Apply one compacted cursor using the selected callback organization."""
    function = _split_slot if split else _compact_slot
    return function(carry, context, cursor, capacity)


def secondary_candidate(keys, states, players, moves, reached_target,
                        target_raised, *, strategy, capacity):
    """Apply S0–S3 to the batch and return keys and states.

    ``target_raised`` is the pre-hit boost snapshot. ``strategy`` and ``capacity``
    must be static when this function is jitted. Collect diagnostics separately
    so the control does not pay for a duplicate roll in timed runs.
    """
    if strategy not in ("S0", "S1", "S2", "S3"):
        raise ValueError("strategy must be S0, S1, S2 or S3")
    if capacity < 1 or states.active_index.shape[0] < 1:
        raise ValueError("capacity and batch width must be positive")
    if strategy == "S0":
        keys_out, states_out = jax.vmap(
            lambda key, state, player, move, reached, raised:
            secondary_effects(key, state, player, move, reached_target=reached,
                              target_raised=raised))(
                                  keys, states, players, moves, reached_target, target_raised)
    else:
        keys_after_roll, ability, slots, counts, allowed, _ = jax.vmap(_prepare_lane)(
            keys, states, players, moves, reached_target, target_raised)
        context = players, moves, ability, slots, counts, allowed, target_raised
        carry = keys_after_roll, states
        if strategy == "S1":
            carry = _full_slot(carry, context, 0)
        apply = partial(_secondary_step, context=context, capacity=capacity, split=strategy == "S3")
        carry = jax.lax.fori_loop(int(strategy == "S1"), jnp.max(counts), apply, carry)
        keys_out, states_out = jax.vmap(
            lambda key, state, player, move, reached:
            kings_rock_flinch(key, state, player, move, reached_target=reached))(
                carry[0], carry[1], players, moves, reached_target)
    return keys_out, states_out


def secondary_diagnostics(keys, states, players, moves, reached_target, target_raised):
    """Return sampled slot counts and the pre-effect target eligibility snapshot."""
    _, _, _, counts, allowed, triggered = jax.vmap(_prepare_lane)(
        keys, states, players, moves, reached_target, target_raised)
    return {"triggered": triggered, "slot_count": counts,
            "eligible_counts": jnp.stack([jnp.sum(counts > cursor) for cursor in range(3)]),
            "target_allowed": allowed}


def _common_target(key, state, *, target, move, ability, index):
    """Apply ordinary target effects in their production order."""
    effects = move.secondaries
    status = effects.status[index]
    key, state = jax.lax.cond(status != Status.NONE, _secondary_status, _unchanged_secondary,
                              key, state, target, status, ability, move.identifier[0])
    key, state = jax.lax.cond(effects.confusion[index], _secondary_confusion, _unchanged_secondary,
                              key, state, target, ability)
    state = stat_changes(state, target, effects.stats[index], effects.stages[index], True,
                         target_ability=ability, source=1-target)
    volatile = state.volatile_status
    flinch = effects.flinch[index] & (ability != AbilityEnum.INNER_FOCUS)
    return key, state.replace(volatile_status=volatile.replace(
        flinched=volatile.flinched.at[target, 0].set(volatile.flinched[target, 0] | flinch)))


def _common_slot(cursor, carry, *, slots, player, target, target_allowed, move, ability, target_raised):
    """Apply a common slot while preserving target-before-user order."""
    index = slots[cursor]
    target_effect = partial(_common_target, target=target, move=move, ability=ability, index=index)
    key, state = jax.lax.cond(target_allowed, target_effect, _unchanged_secondary, *carry)
    effects = move.secondaries
    stages = effects.user_stages[index]
    allowed = jnp.any(stages != 0) & (state.active_field('current_hp', player)[0] > 0)
    return key, jax.lax.cond(allowed, partial(_apply_user_secondary, player=player,
                                             stats=effects.user_stats[index], stages=stages),
                             _unchanged, state)


def _split_slot(carry, context, cursor, capacity):
    """Keep exceptional callbacks on their own masked lane group."""
    player, move, ability, slots, count, allowed, raised = context
    slot = slots[:, cursor]
    ident = move.identifier[:, 0]
    restricted = jnp.take_along_axis(move.secondaries.restriction, slot[:, None], axis=1)[:, 0]
    special = (slot == 0) & ((ident == 664) | (ident == 807) | (ident == 914))
    exceptional = allowed & (restricted | special)
    common = player, move, ability, slots, jnp.where(exceptional, 0, count), allowed, raised
    exceptional_context = player, move, ability, slots, jnp.where(exceptional, count, 0), allowed, raised
    updated = _full_slot(carry, common, cursor, common=True)
    return jax.lax.cond(jnp.any(exceptional & (count > cursor)),
                        partial(_compact_slot, context=exceptional_context, cursor=cursor, capacity=capacity),
                        _unchanged, updated)
