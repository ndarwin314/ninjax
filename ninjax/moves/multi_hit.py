"""Multi hit helpers for immutable JAX battle state."""
from functools import partial
import os
from typing import Tuple

import chex
import jax
import jax.numpy as jnp
import jax.random as random

from ninjax.enums.abilities import AbilityEnum
from ninjax.enums.items import ItemEnum
from ninjax.enums.moves import HitRule
from ninjax.enums.pokemon import StatEnum, Status
from ninjax.moves.finalization import finish_damaging_move
from ninjax.moves.hit_resolution import resolve_damaging_hit
from ninjax.moves.model import Move
from ninjax.moves.properties import accuracy_fields, move_accuracy_from_fields
from ninjax.records.events import EventKind, RECORD_EVENTS, emit
from ninjax.records.pending import commit_pending, empty_pending
from ninjax.records.hits import HitOutcome, record_hit
from ninjax.side.stat_effects import conditional_reduce_boosts
from ninjax.side.state import BattleState
from ninjax.side.updates import conditional_add_boosts


# Diagnostic variant, selected before JAX traces the battle engine.
_PENDING_HITS = RECORD_EVENTS and os.environ.get('NINJAX_BENCH_PENDING_HITS') == '1'
_PENDING_HIT_CAPACITY = 16


# These fields belong to action selection, switching, or turn progression.
# Hit callbacks may read them, but only the outer action can change them.
_HIT_LOOP_INVARIANT_FIELDS = (
    'legal_action_mask', 'can_tera', 'revival_requested',
    'entry_recovery', 'roster', 'turn_number', 'trick_room_duration',
    'gravity_duration', 'magic_room_duration', 'wonder_room_duration',
    'fairy_lock_turns', 'turn_type',
)


def do_damaging_move(
    key: chex.PRNGKey, state: BattleState, attacker_idx, move: Move, stat_index, boost_value,
    *, hit_loop_eligible=True, scalar_stats=False,
) -> Tuple[chex.PRNGKey, BattleState]:
    """Resolve a damaging move and finalize it once.

    ``attacker_idx`` is a player index in a singles battle. ``stat_index`` and
    ``boost_value`` are unused operands shared with the other hit branches.
    Critical-hit and damage-roll keys are split independently for each hit.
    Per-hit accuracy and hit-count policy are carried by the move metadata.
    ``hit_loop_eligible`` lets a batched caller exclude skipped lanes from
    the hit-loop continuation predicate.
    """
    return resolve_multi_hit(key, state, attacker_idx, move, hit_loop_eligible=hit_loop_eligible, scalar_stats=scalar_stats)


def sample_hit_count(key, rule, ability, item):
    """Sample curated hit-count policies; return an advanced key and count."""
    key, count_key, extra_key = random.split(key, 3)
    roll = random.randint(count_key, (), 0, 20)
    ordinary = jnp.where(roll < 7, 2, jnp.where(roll < 14, 3, jnp.where(roll < 17, 4, 5)))
    dice = item == ItemEnum.LOADED_DICE
    skill = ability == AbilityEnum.SKILL_LINK
    standard = jnp.where(skill, 5, jnp.where(dice, random.randint(extra_key, (), 4, 6), ordinary))
    population = jnp.where(dice, random.randint(extra_key, (), 4, 11), 10)
    return key, jnp.where(
        rule == HitRule.SINGLE, 1, jnp.where(
            rule == HitRule.TWO_TO_FIVE, standard, jnp.where(
                rule == HitRule.FIXED_TWO, 2, jnp.where(
                    rule == HitRule.FIXED_THREE, 3, population))))


def _single_hit_count(k):
    """Select one hit without consuming a hit-count key."""
    return (k, jnp.int32(1))


def _sample_move_hit_count(k, *, hit_rule, ability, item):
    """Sample hits using the move rule and effective attacker modifiers."""
    return sample_hit_count(k, hit_rule, ability, item)


def _check_multi_hit_accuracy(k, *, move, fields):
    """Advance the key for this independent accuracy check."""
    k, subkey = random.split(k)
    return k, random.uniform(subkey) < move_accuracy_from_fields(move, *fields)[0]


def _apply_multi_hit(args, *, move, index, contributors, attacker_idx, beat_up, scalar_stats):
    """Apply this hit at its indexed base power."""
    key, state, hits = args
    power = jnp.where(move.escalating_power, move.base_power * (index+1), move.base_power)
    contributor = contributors[jnp.minimum(index, 5)]
    base_attack = state.team.stat_table.base_stats[attacker_idx, contributor, StatEnum.ATTACK]
    power = jnp.where(beat_up, 5 + base_attack // 10, power)
    one = move.replace(base_power=power)
    key, state, _, _ = resolve_damaging_hit(key, state, attacker_idx, one, index, scalar_stats=scalar_stats)
    return key, state, hits + 1


def _emit_multi_hit_miss(s, *, attacker_idx):
    """Announce a failed accuracy check on a later hit."""
    return emit(s, EventKind.MISS, 1-attacker_idx)


def _record_multi_hit_miss(s, *, index, attacker_idx):
    """Record a later-hit miss at its attempt index."""
    return record_hit(s, index, 1-attacker_idx, HitOutcome.MISS)


def _attempt_multi_hit(args, *, per_hit, index, move, beat_up, attacker_idx, contributors, scalar_stats):
    """Check later-hit accuracy and apply its result."""
    key, state, hits = args
    # Read accuracy fields after the preceding hit, then roll only when needed.
    fields = accuracy_fields(state, attacker_idx, move)
    key, hit = jax.lax.cond(
        per_hit & (index > 0),
        partial(_check_multi_hit_accuracy, move=move, fields=fields),
        _successful_check,
        key,
    )
    key, state, hits = jax.lax.cond(
        hit,
        partial(
            _apply_multi_hit,
            move=move,
            index=index,
            contributors=contributors,
            attacker_idx=attacker_idx,
            beat_up=beat_up,
            scalar_stats=scalar_stats,
        ),
        _identity,
        (key, state, hits),
    )
    state = jax.lax.cond(~hit, partial(_emit_multi_hit_miss, attacker_idx=attacker_idx), _identity, state)
    state = jax.lax.cond(
        ~hit,
        partial(_record_multi_hit_miss, index=index, attacker_idx=attacker_idx),
        _identity,
        state,
    )
    return key, state, hits


def _hit_loop_state(state):
    """Drop the fixed-shape move bank and invariant leaves from the hit loop carry."""
    # None has no PyTree leaves. Hit callbacks always receive a restored state.
    return state.replace(team=state.team.replace(moves=None),
                         **dict.fromkeys(_HIT_LOOP_INVARIANT_FIELDS))


def _restore_hit_loop_state(state, invariants):
    """Restore per-move invariants with their original shapes and dtypes."""
    move_bank, fields = invariants
    return state.replace(team=state.team.replace(moves=move_bank), **fields)


def _attempt_loop_hit(loop, *, invariants, per_hit, move, beat_up, attacker_idx, contributors, scalar_stats):
    """Attempt the current hit with the full state, then advance the cursor."""
    index, (key, state, hits) = loop
    state = _restore_hit_loop_state(state, invariants)
    key, state, hits = _attempt_multi_hit(
        (key, state, hits), per_hit=per_hit, index=index, move=move,
        beat_up=beat_up, attacker_idx=attacker_idx, contributors=contributors, scalar_stats=scalar_stats)
    return index + 1, (key, _hit_loop_state(state), hits)


def _can_continue_hit_loop(loop, *, attacker_idx, target_hits, single, hit_loop_eligible):
    """Continue while the lane has another eligible hit to attempt."""
    index, (_, state, hits) = loop
    # Contact can induce sleep between hits; a move called by Sleep Talk
    # is allowed to continue while its user is asleep.
    awake = (index == 0) | (state.active_field('status', attacker_idx)[0] != Status.SLEEP) | state.volatile_status.called_move.sleep_talk_active[attacker_idx, 0]
    can_hit = (state.active_field('current_hp', attacker_idx)[0] > 0) & (state.active_field('current_hp', 1-attacker_idx)[0] > 0) & awake
    # A later-hit miss advances the cursor without increasing the hit count.
    return hit_loop_eligible & (index < 10) & (index == hits) & (index < target_hits) & (single | can_hit)


def _run_hit_loop(key, state, *, attacker_idx, target_hits, single, hit_loop_eligible,
                  move, beat_up, per_hit, contributors, scalar_stats):
    """Run the hit loop and return the advanced key, restored state and hit count."""
    invariants = (state.team.moves, {name: getattr(state, name) for name in _HIT_LOOP_INVARIANT_FIELDS})
    _, (key, state, hits) = jax.lax.while_loop(
        partial(_can_continue_hit_loop, attacker_idx=attacker_idx, target_hits=target_hits, single=single,
                hit_loop_eligible=hit_loop_eligible),
        partial(_attempt_loop_hit, invariants=invariants, attacker_idx=attacker_idx, move=move,
                beat_up=beat_up, per_hit=per_hit, contributors=contributors, scalar_stats=scalar_stats),
        (jnp.int32(0), (key, _hit_loop_state(state), jnp.int32(0))),
    )
    return key, _restore_hit_loop_state(state, invariants), hits


def _commit_hit_loop(operand):
    """Append the small loop history to its previously committed prefix."""
    _, initial_state, key, state, hits = operand
    return key, state.replace(events=commit_pending(initial_state.events, state.events)), hits


def _replay_hit_loop(operand, *, attacker_idx, target_hits, single, hit_loop_eligible,
                     move, beat_up, per_hit, contributors, scalar_stats):
    """Replay from the original key and history when pending rows do not fit."""
    initial_key, initial_state, _, candidate, _ = operand
    # Under vmap both cond branches are traced and may execute. Gate the
    # replay loop itself so a batch with no overflow executes zero retries.
    hit_loop_eligible = hit_loop_eligible & candidate.events.overflow
    return _run_hit_loop(initial_key, initial_state, attacker_idx=attacker_idx, target_hits=target_hits,
                         single=single, hit_loop_eligible=hit_loop_eligible, move=move, beat_up=beat_up,
                         per_hit=per_hit, contributors=contributors, scalar_stats=scalar_stats)


def _scale_shot_boosts(s, *, attacker_idx):
    """Lower Defense and raise Speed once after a successful Scale Shot."""
    return conditional_add_boosts(conditional_reduce_boosts(s, attacker_idx, True, StatEnum.DEFENSE, 1, False),
                                             attacker_idx, True, StatEnum.SPEED, 1)


def _roll_self_effect(k, *, move):
    """Sample a once-per-move self effect with the explicit battle key."""
    k, subkey = random.split(k)
    return k, random.uniform(subkey) < move.self_chance[0]


def resolve_multi_hit(key, state: BattleState, attacker_idx, move: Move, *, hit_loop_eligible=True,
                      scalar_stats=False, buffered_hits=True):
    """Resolve up to ten eligible hits with a reduced state carry, then finalize once.

    A staged caller can suppress loop iterations for a lane whose result its
    outer route discards. That outer route owns the skipped key and state.
    A staged route that already owns the writer may disable the default hit block.
    """
    ability = state.ability[attacker_idx, 0]
    item = state.active_field('item', attacker_idx)[0]
    defender = state.combat_active[1-attacker_idx]
    beat_up = move.identifier[0] == 251
    # Beat Up includes the user even when statused; eligible teammates must
    # be selected, alive and status-free. Preserve party order for its hits.
    slots = jnp.arange(6)
    eligible = state.roster[attacker_idx] & ((slots == state.active_index[attacker_idx, 0]) |
        ((state.team.current_hp[attacker_idx, :, 0] > 0) & (state.team.status[attacker_idx, :, 0] == Status.NONE)))
    contributors = jnp.nonzero(eligible, size=6, fill_value=0)[0]
    hit_rule = move.hit_rule[0]
    key, target_hits = jax.lax.cond(
        hit_rule == HitRule.SINGLE,
        _single_hit_count,
        partial(_sample_move_hit_count, hit_rule=hit_rule, ability=ability, item=item),
        key,
    )
    target_hits = jnp.where(beat_up, jnp.sum(eligible), target_hits)
    # Loaded Dice and Skill Link remove multiaccuracy in the pinned generation.
    per_hit = move.per_hit_accuracy[0] & (ability != AbilityEnum.SKILL_LINK) & (item != ItemEnum.LOADED_DICE)
    # History consumers run outside the hit loop. Capture events separately,
    # then replay the whole loop from its original key if the small block fills.
    # This preserves overflow and arbitrary event counts without truncation.
    single = (hit_rule == HitRule.SINGLE) & ~beat_up
    loop_options = dict(attacker_idx=attacker_idx, target_hits=target_hits, single=single,
                        hit_loop_eligible=hit_loop_eligible, move=move, beat_up=beat_up,
                        per_hit=per_hit, contributors=contributors, scalar_stats=scalar_stats)
    if _PENDING_HITS:
        initial_key, initial_state = key, state
        local_size = min(_PENDING_HIT_CAPACITY, state.events.data.shape[0])
        state = state.replace(events=empty_pending(local_size))
        key, state, hits = _run_hit_loop(key, state, **loop_options)
        operand = (initial_key, initial_state, key, state, hits)
        key, state, hits = jax.lax.cond(state.events.overflow,
                                        partial(_replay_hit_loop, **loop_options), _commit_hit_loop, operand)
    elif buffered_hits:
        # The whole destination is a conservative capacity for the live
        # hit sequence. Later rows can only affect sticky overflow, so the
        # default path keeps history outside the loop without a replay graph.
        history = state.events
        state = state.replace(events=empty_pending(history.data.shape[0]))
        key, state, hits = _run_hit_loop(key, state, **loop_options)
        state = state.replace(events=commit_pending(history, state.events))
    else:
        key, state, hits = _run_hit_loop(key, state, **loop_options)
    # Only this move's contiguous successful prefix counts toward recoil.
    damage = state.hit_results[:].damage
    hp_lost = jnp.sum(jnp.where(jnp.arange(damage.size) < hits, damage, 0), dtype=jnp.int32)
    # Scale Shot (Showdown move ID 799) lowers Defense and raises Speed after hitting.
    history = state.events
    state = state.replace(events=empty_pending(2))
    state = jax.lax.cond(
        (move.identifier[0] == 799) & (hits > 0) & (state.active_field('current_hp', attacker_idx)[0] > 0),
        partial(_scale_shot_boosts, attacker_idx=attacker_idx),
        _identity,
        state,
    )
    state = state.replace(events=commit_pending(history, state.events))
    # One roll gates the whole self-boost vector, allowing future omniboost
    # moves. Guaranteed changes consume no additional random key.
    key, self_effect = jax.lax.cond(
        (move.self_chance[0] < 1) & jnp.any(move.self_stages != 0),
        partial(_roll_self_effect, move=move),
        _successful_check,
        key,
    )
    return key, finish_damaging_move(state, attacker_idx, move, hp_lost, defender, self_effect)


def _successful_check(k):
    """Return success without consuming a random key."""
    return (k, jnp.bool_(True))


def _identity(x):
    """Preserve the operand when a conditional effect is skipped."""
    return x
