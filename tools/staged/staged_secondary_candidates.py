"""Controlled secondary-effect inputs for a saved staged damage replay.

The two probe cases differ only in the inactive Population Bomb lane's three
secondary probabilities.  The live lane and every other operand are fixed.
"""
from functools import partial

import jax
import jax.numpy as jnp
import numpy as np

from ninjax.enums.moves import MoveFlags, SecondaryEffectType
from ninjax.enums.pokemon import StatEnum
from ninjax.moves import routing
from tools import benchmark_damage_replay as damage_replay
from tools import benchmark_staged_step as bench
from tools.staged import staged_compact_candidates as compact_candidates
from tools.staged.staged_route_experiments import (
    _compact_flat_layout, _eligible, _run_compact, _selected_inputs, route_eligible_mask,
)


def _replace_secondary(data, lane, probabilities):
    """Set the probabilities on one lane without modifying its other metadata."""
    move = data[0][1][-1][0]
    secondaries = move.secondaries.replace(
        probabilities=move.secondaries.probabilities.at[lane].set(probabilities),
    )
    return damage_replay.replace_hit_move(data, move.replace(secondaries=secondaries))


def prepare_probe(data, input_tree):
    """Create matched zero and guaranteed inactive-secondary cases.

    Returns the flattened inputs plus the live and inactive lane indices.
    The original move's independent sampling mode is required, because
    exclusive sampling cannot trigger all three secondary slots.
    """
    mask = np.asarray(route_eligible_mask("damage", input_tree, *jax.tree.leaves(data)))
    move = data[0][1][-1][0]
    identifiers = np.asarray(move.identifier).reshape(-1)
    live = np.flatnonzero(mask)
    inactive = np.flatnonzero((identifiers == 860) & ~mask)
    if len(live) != 1 or len(inactive) != 1 or identifiers[live[0]] != 585:
        raise ValueError(f"Unexpected pass-two lane routing: {mask=}, {identifiers=}")
    live, inactive = int(live[0]), int(inactive[0])
    if int(np.asarray(move.secondaries.mode)[inactive, 0]) != int(SecondaryEffectType.DEFAULT):
        raise ValueError("The inactive move must use independent secondary rolls")
    if int(np.asarray(move.move_flags)[inactive, 0]) & int(MoveFlags.SHEER_FORCE_BOOST):
        raise ValueError("Sheer Force suppression prevents the guaranteed-slot probe")

    zero = _replace_secondary(data, inactive, jnp.zeros(3, dtype=jnp.float32))
    guaranteed = _replace_secondary(data, inactive, jnp.ones(3, dtype=jnp.float32))
    zero_leaves = tuple(jax.tree.leaves(zero))
    guaranteed_leaves = tuple(jax.tree.leaves(guaranteed))
    if len(zero_leaves) != len(guaranteed_leaves):
        raise AssertionError("The probe must retain the original PyTree layout")
    return {"secondary_zero": zero_leaves, "secondary_guaranteed": guaranteed_leaves}, live, inactive


def verify_probe_outputs(outputs, input_tree, live, inactive):
    """Compare key and complete state on all lanes of the matched probe."""
    zero = jax.tree.unflatten(input_tree, outputs["secondary_zero"])
    guaranteed = jax.tree.unflatten(input_tree, outputs["secondary_guaranteed"])
    matched = bench.check_reference(guaranteed[1:], bench.to_host(zero[1:]))
    return {"matched_key_and_state_leaves": matched, "live_lane": live, "inactive_lane": inactive}


def prepare_live_three_secondary_control(data, live, inactive):
    """Configure three guaranteed independent user boosts on the live move.

    The attack, defense, and speed boosts give distinct observable effects.
    The inactive Population Bomb's secondary probabilities are set to zero.
    """
    data = _replace_secondary(data, inactive, jnp.zeros(3, dtype=jnp.float32))
    move = data[0][1][-1][0]
    secondaries = move.secondaries
    probabilities = secondaries.probabilities.at[live].set(jnp.ones(3, dtype=jnp.float32))
    mode = secondaries.mode.at[live, 0].set(jnp.int32(SecondaryEffectType.DEFAULT))
    user_stats = secondaries.user_stats.at[live, :, 0].set(jnp.int32(
        [StatEnum.ATTACK, StatEnum.DEFENSE, StatEnum.SPEED]))
    user_stages = secondaries.user_stages.at[live, :, 0].set(jnp.int32([1, 1, 1]))
    secondaries = secondaries.replace(probabilities=probabilities, mode=mode,
                                      user_stats=user_stats, user_stages=user_stages)
    return damage_replay.replace_hit_move(data, move.replace(secondaries=secondaries))


def verify_live_three_secondary_control(input_data, output, input_tree, live):
    """Require all three distinct guaranteed user boosts to be observed."""
    result = jax.tree.unflatten(input_tree, output)
    route = input_data[0][1]
    player = int(np.asarray(route[3])[live])
    stats = np.asarray([StatEnum.ATTACK, StatEnum.DEFENSE, StatEnum.SPEED], dtype=np.int32)
    before = np.asarray(input_data[2].boosts.normal_boosts)[live, player, stats]
    after = np.asarray(result[2].boosts.normal_boosts)[live, player, stats]
    if not np.array_equal(after, np.minimum(before + 1, 6)) or np.any(before >= 6):
        raise AssertionError(f"Expected three live user boosts; {before=}, {after=}")
    return {"live_player": player, "boosts_before": before.tolist(), "boosts_after": after.tolist()}


def _secondary_gated_damage(data):
    """Mask speculative secondary rolls only on discarded damage routes."""
    context, key, state = data
    route = context[1]
    player, delayed, effects, ready = route[3], *route[6:9]
    move, branch, stat, boost, _, _ = route[-1]
    selected = effects & ~delayed & ready & (branch == 0)
    secondaries = move.secondaries.replace(
        probabilities=jnp.where(selected, move.secondaries.probabilities, 0),
    )
    callback_move = move.replace(secondaries=secondaries)
    key, state = jax.lax.cond(
        selected, partial(routing.do_damaging_move, hit_loop_eligible=selected),
        routing._skip_hit_effects, key, state, player, callback_move, stat, boost,
    )
    return context, key, state


def _execute_flat(executable, *values):
    """Call a full-boundary stage executable with its original flat ABI."""
    return executable(*values)


def candidate_adapter(name, input_tree):
    """Return the original flat-ABI adapter for a secondary-route gate."""
    if name == "secondary_gate":
        return _execute_flat
    if name == "compact_damage_secondary":
        return compact_candidates.candidate_adapter("damage", input_tree)
    raise ValueError("Unknown secondary candidate")


def _compact_secondary_damage(*values, input_tree):
    """Run compact damage while suppressing discarded lanes' secondary rolls."""
    inputs = jax.tree.unflatten(input_tree, values)
    key, state, player, move, stat, boost, delayed, effects, ready, branch, forced = inputs
    selected = _eligible("damage", delayed, effects, ready, branch, forced)
    secondaries = move.secondaries.replace(
        probabilities=jnp.where(selected[..., None], move.secondaries.probabilities, 0),
    )
    callback_move = move.replace(secondaries=secondaries)
    result = _run_compact((key, state, player, callback_move, stat, boost,
                           delayed, effects, ready, branch, forced), kind="damage")
    return tuple(jax.tree.leaves(result))


def lower_candidate(name, values, input_tree):
    """Lower the secondary gate for the stage's recorded batched input tree."""
    adapter = candidate_adapter(name, input_tree)
    if name == "secondary_gate":
        function = partial(bench.batch_stage, function=_secondary_gated_damage,
                           input_tree=input_tree, output_trees=[], mapping="vmap")
        lowered = jax.jit(function).lower(*values)
    else:
        data = jax.tree.unflatten(input_tree, values)
        _, compact_tree = jax.tree.flatten(_selected_inputs(data))
        indices, _ = _compact_flat_layout(input_tree)
        operands = tuple(values[index] for index in indices)
        lowered = jax.jit(partial(_compact_secondary_damage, input_tree=compact_tree)).lower(*operands)
    return lowered, adapter
