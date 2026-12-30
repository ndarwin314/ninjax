"""Research-only boundaries for splitting a damaging move after its first hit.

All functions operate on one lane and can be vmapped.  The caller retains the
original lane order and carries every leaf when gathering continuation lanes.
The first and final phases must also run for lanes without a continuation.
"""
from functools import partial

import jax
import jax.numpy as jnp

from ninjax.enums.abilities import AbilityEnum
from ninjax.enums.items import ItemEnum
from ninjax.enums.moves import HitRule
from ninjax.enums.pokemon import Status
from ninjax.moves.finalization import finish_damaging_move
from ninjax.moves import multi_hit
from ninjax.records.hits import HitOutcome


# These fields belong to queued or delayed action processing, outside a hit.
EXTRA_INVARIANTS = ('last_executed_move', 'called_continuations', 'delayed_attacks', 'instruct_request')


def do_single_hit(key, state, attacker_idx, move, stat_index, boost_value, *,
                  hit_loop_eligible=True, scalar_stats=False):
    """Resolve a homogeneous single-hit lane using a dedicated executable.

    The caller must select moves with SINGLE hit rule and exclude Beat Up.
    The unused stat and boost operands match ``do_damaging_move``.  As in
    that function, the caller owns the result for skipped routes.
    """
    del stat_index, boost_value
    defender = state.combat_active[1 - attacker_idx]
    index = jnp.int32(0)
    hits = jnp.int32(0)
    target_hits = jnp.int32(1)
    per_hit = jnp.bool_(False)
    beat_up = jnp.bool_(False)
    contributors = jnp.zeros((6,), dtype=jnp.int32)
    key, state, hits = jax.lax.cond(
        hit_loop_eligible,
        partial(multi_hit._attempt_multi_hit, per_hit=per_hit, index=index,
                move=move, beat_up=beat_up, attacker_idx=attacker_idx,
                contributors=contributors, scalar_stats=scalar_stats),
        multi_hit._identity,
        (key, state, hits),
    )
    carry = (key, state, hits, index, target_hits, per_hit, beat_up, contributors, defender)
    return finish_hit_sequence(carry, attacker_idx, move)


def initialize_hit_sequence(key, state, attacker_idx, move):
    """Sample the production hit policy and build a zero-cursor carry."""
    ability = state.ability[attacker_idx, 0]
    item = state.active_field('item', attacker_idx)[0]
    defender = state.combat_active[1 - attacker_idx]
    beat_up = move.identifier[0] == 251
    slots = jnp.arange(6)
    eligible = state.roster[attacker_idx] & (
        (slots == state.active_index[attacker_idx, 0]) |
        ((state.team.current_hp[attacker_idx, :, 0] > 0) &
         (state.team.status[attacker_idx, :, 0] == Status.NONE)))
    contributors = jnp.nonzero(eligible, size=6, fill_value=0)[0]
    hit_rule = move.hit_rule[0]
    key, target_hits = jax.lax.cond(
        hit_rule == HitRule.SINGLE,
        multi_hit._single_hit_count,
        partial(multi_hit._sample_move_hit_count, hit_rule=hit_rule, ability=ability, item=item),
        key,
    )
    target_hits = jnp.where(beat_up, jnp.sum(eligible), target_hits)
    per_hit = move.per_hit_accuracy[0] & (ability != AbilityEnum.SKILL_LINK) & (item != ItemEnum.LOADED_DICE)
    return key, state, jnp.int32(0), jnp.int32(0), target_hits, per_hit, beat_up, contributors, defender


def start_hit_sequence(key, state, attacker_idx, move, *, hit_loop_eligible=True, scalar_stats=False):
    """Sample the production hit policy and attempt the first eligible hit."""
    key, state, hits, index, target_hits, per_hit, beat_up, contributors, defender = (
        initialize_hit_sequence(key, state, attacker_idx, move))
    single = (move.hit_rule[0] == HitRule.SINGLE) & ~beat_up
    attempt = multi_hit._can_continue_hit_loop(
        (index, (key, state, hits)), attacker_idx=attacker_idx,
        target_hits=target_hits, single=single, hit_loop_eligible=hit_loop_eligible)
    key, state, hits = jax.lax.cond(
        attempt,
        partial(multi_hit._attempt_multi_hit, per_hit=per_hit, index=index,
                move=move, beat_up=beat_up, attacker_idx=attacker_idx,
                contributors=contributors, scalar_stats=scalar_stats),
        multi_hit._identity,
        (key, state, hits),
    )
    index = index + attempt.astype(jnp.int32)
    return key, state, hits, index, target_hits, per_hit, beat_up, contributors, defender


def needs_continuation(carry, attacker_idx, move, *, hit_loop_eligible=True):
    """Return whether this lane would enter the production loop again."""
    key, state, hits, index, target_hits, _, beat_up, _, _ = carry
    single = (move.hit_rule[0] == HitRule.SINGLE) & ~beat_up
    return multi_hit._can_continue_hit_loop(
        (index, (key, state, hits)), attacker_idx=attacker_idx,
        target_hits=target_hits, single=single, hit_loop_eligible=hit_loop_eligible)


def continue_hit_sequence(carry, attacker_idx, move, *, hit_loop_eligible=True, scalar_stats=False,
                          extra_invariants=()):
    """Continue after the first hit with optional isolated event history."""
    options = dict(hit_loop_eligible=hit_loop_eligible, scalar_stats=scalar_stats,
                   extra_invariants=extra_invariants)
    if not multi_hit._PENDING_HITS:
        return _continue_hit_sequence_plain(carry, attacker_idx, move, **options)
    state = carry[1]
    size = min(multi_hit._PENDING_HIT_CAPACITY, state.events.data.shape[0])
    local = carry[:1] + (state.replace(events=multi_hit.empty_pending(size)),) + carry[2:]
    result = _continue_hit_sequence_plain(local, attacker_idx, move, **options)
    return jax.lax.cond(result[1].events.overflow,
                        partial(_replay_continuation, attacker_idx=attacker_idx, move=move, **options),
                        _commit_continuation, (carry, result))


def _replay_continuation(operand, *, attacker_idx, move, hit_loop_eligible, scalar_stats, extra_invariants):
    """Rerun from the original key, cursor and history when the local block fills."""
    original, candidate = operand
    # Keep the retry loop inactive on successful lanes even under vmap.
    hit_loop_eligible = hit_loop_eligible & candidate[1].events.overflow
    return _continue_hit_sequence_plain(original, attacker_idx, move, hit_loop_eligible=hit_loop_eligible,
                                        scalar_stats=scalar_stats, extra_invariants=extra_invariants)


def _commit_continuation(operand):
    """Commit continuation events in order after all pending hits have resolved."""
    original, result = operand
    state = result[1].replace(events=multi_hit.commit_pending(original[1].events, result[1].events))
    return result[:1] + (state,) + result[2:]


def _continue_hit_sequence_plain(carry, attacker_idx, move, *, hit_loop_eligible=True, scalar_stats=False,
                          extra_invariants=()):
    """Run the remaining production loop on one gathered lane."""
    key, state, hits, index, target_hits, per_hit, beat_up, contributors, defender = carry
    single = (move.hit_rule[0] == HitRule.SINGLE) & ~beat_up
    fields = multi_hit._HIT_LOOP_INVARIANT_FIELDS + extra_invariants
    invariants = (state.team.moves, {name: getattr(state, name) for name in fields})
    index, (key, state, hits) = jax.lax.while_loop(
        partial(multi_hit._can_continue_hit_loop, attacker_idx=attacker_idx,
                target_hits=target_hits, single=single, hit_loop_eligible=hit_loop_eligible),
        partial(attempt_reduced_hit, invariants=invariants, extra_invariants=extra_invariants,
                attacker_idx=attacker_idx,
                move=move, beat_up=beat_up, per_hit=per_hit,
                contributors=contributors, scalar_stats=scalar_stats),
        (index, (key, reduced_state(state, extra_invariants), hits)),
    )
    state = multi_hit._restore_hit_loop_state(state, invariants)
    return key, state, hits, index, target_hits, per_hit, beat_up, contributors, defender


def reduced_state(state, extra_invariants):
    """Remove verified action-level fields without invoking state defaults."""
    state = multi_hit._hit_loop_state(state)
    if not extra_invariants:
        return state
    # These two fields auto-allocate on None, so use empty leaves in the carry.
    return state.replace(last_executed_move=(), called_continuations=(),
                         delayed_attacks=None, instruct_request=None)


def attempt_reduced_hit(loop, *, invariants, extra_invariants, **hit_operands):
    """Restore fields before callbacks and shed them again between iterations."""
    index, (key, state, hits) = loop
    state = multi_hit._restore_hit_loop_state(state, invariants)
    key, state, hits = multi_hit._attempt_multi_hit((key, state, hits), index=index, **hit_operands)
    return index + 1, (key, reduced_state(state, extra_invariants), hits)


def finish_hit_sequence(carry, attacker_idx, move):
    """Perform the once-per-move effects using the original finalization order."""
    key, state, hits, _, _, _, _, _, defender = carry
    damage = state.hit_results[:].damage
    hp_lost = jnp.sum(jnp.where(jnp.arange(damage.size) < hits, damage, 0), dtype=jnp.int32)
    state = jax.lax.cond(
        (move.identifier[0] == 799) & (hits > 0) & (state.active_field('current_hp', attacker_idx)[0] > 0),
        partial(multi_hit._scale_shot_boosts, attacker_idx=attacker_idx),
        multi_hit._identity,
        state,
    )
    key, self_effect = jax.lax.cond(
        (move.self_chance[0] < 1) & jnp.any(move.self_stages != 0),
        partial(multi_hit._roll_self_effect, move=move),
        multi_hit._successful_check,
        key,
    )
    return key, finish_damaging_move(state, attacker_idx, move, hp_lost, defender, self_effect)


def sequence_diagnostics(carry, attacker_idx, move, *, hit_loop_eligible=True):
    """Describe one completed hit loop before once-per-move finalization.

    Attempt counts come from the loop cursor, avoiding stale unused record
    slots.  Faint and sleep flags describe the stopping condition and may
    coincide.  Damage and power rules are metadata categories, not a count
    of which internal arithmetic branches actually ran.
    """
    _, state, hits, index, target_hits, _, _, _, _ = carry
    outcomes = state.hit_results.data[:, 4]
    attempted = jnp.arange(outcomes.shape[0]) < index
    pending = hit_loop_eligible & (index > 0) & (index < target_hits) & (index < 10)
    attacker_hp = state.active_field('current_hp', attacker_idx)[0]
    defender_hp = state.active_field('current_hp', 1 - attacker_idx)[0]
    asleep = ((state.active_field('status', attacker_idx)[0] == Status.SLEEP) &
              ~state.volatile_status.called_move.sleep_talk_active[attacker_idx, 0])
    return {
        'attempted': index,
        'successful': jnp.sum(attempted & (outcomes == HitOutcome.HIT)),
        'target_hits': target_hits,
        'miss_exit': hit_loop_eligible & (index > 0) & (index != hits),
        'attacker_faint_exit': pending & (index == hits) & (attacker_hp <= 0),
        'defender_faint_exit': pending & (index == hits) & (defender_hp <= 0),
        'sleep_exit': pending & (index == hits) & asleep,
        'damage_rule': move.damage_rule[0],
        'power_rule': move.power_rule[0],
    }


def continuation_lane_summary(first_carry, completed_carry, continuation_mask, *, capacity):
    """Summarize a separate full-width diagnostic replay of A7's continuation.

    Both carries are batched in the original lane order. The first carry is
    sampled immediately after the first attempt and the completed carry is
    produced by continuing *all* eligible lanes with the same inputs. The
    mask is the production continuation predicate evaluated at the first
    boundary. Counts describe attempted hits, including a final miss, and
    do not infer actual GPU lane activity from the mask.
    """
    initial_index = first_carry[3]
    final_index = completed_carry[3]
    target_hits = first_carry[4]
    live = jnp.asarray(continuation_mask, dtype=jnp.bool_)
    remaining = jnp.where(live, jnp.maximum(final_index - initial_index, 0), 0)
    # Production limits the cursor to ten attempts. Ten slots also expose
    # unexpected cursor values in the separate diagnostic replay.
    per_iteration = jnp.sum(
        live[:, None] & (remaining[:, None] > jnp.arange(10)), axis=0,
        dtype=jnp.int32)
    count = jnp.count_nonzero(live)
    return {
        'initial_continuation_count': count,
        'capacity': jnp.asarray(capacity, dtype=jnp.int32),
        'overflow': count > capacity,
        'live_lanes_per_iteration': per_iteration,
        'max_continuation_iterations': jnp.max(remaining, initial=0),
        'max_attempted_hits': jnp.max(jnp.where(live, final_index, 0), initial=0),
        'max_target_hits': jnp.max(jnp.where(live, target_hits, 0), initial=0),
    }
