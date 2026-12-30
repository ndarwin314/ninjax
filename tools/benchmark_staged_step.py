"""Benchmark the public singles step with separate device executables.

The timed workload uses legacy action arrays and a batch of independent
decisions. Source slices follow the engine's control-flow boundaries without
patching the engine. Every device result is checked against the public step.
"""
import argparse
from contextlib import contextmanager
import ctypes
from functools import partial
import gc
import hashlib
import inspect
import os
from pathlib import Path
import pickle
import resource
import sys
from textwrap import dedent
from threading import Thread
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
if os.environ.get("NINJAX_ROCM_SITE"):
    sys.path.append(os.environ["NINJAX_ROCM_SITE"])

import jax
from jax.experimental import serialize_executable
from jax import lax
import jax.numpy as jnp
import numpy as np

from ninjax.battle import actions as action_engine, rollback, scheduler
from ninjax.battle.environment import Battle
from ninjax.battle.types import BattleAction, Phase, Transformation
from ninjax.moves import execution, routing
from ninjax.records.events import CAPACITY, PACKED_EVENTS, RECORD_EVENTS, EventBuffer, TransitionEvents, gate_events, unpack_data
from ninjax.records.events import resize_move_announcements
from ninjax.records.pending import commit_pending, empty_pending
from ninjax.tree import stack
from tools.benchmark_execution import _arguments, _report, _watch_rss
from tools.benchmark_gpu_telemetry import GpuTelemetry
from tools.execution_benchmark import _cases, _latency, _throughput


STAGE_TIMEOUT_SECONDS = 600
EVENT_ROLLBACK = os.environ.get("NINJAX_BENCH_EVENT_ROLLBACK") == "1"
CORE_ROLLBACK = os.environ.get("NINJAX_BENCH_CORE_ROLLBACK", "0" if EVENT_ROLLBACK else "1") == "1"


def stage_of(function, name, signature, first, stop=None, tail=""):
    """Compile a span of the existing engine source into its own entry point."""
    function = inspect.unwrap(function)
    source = dedent(inspect.getsource(function))
    start_line = source.index("\n    " + first)
    end_line = source.index("\n    " + stop, start_line) if stop else len(source)
    code = f"def {name}({signature}):{source[start_line:end_line]}\n{tail}"
    namespace = dict(function.__globals__)
    exec(compile(code, inspect.getfile(function), "exec"), namespace)
    return namespace[name]


validate_action = stage_of(
    Battle._step_battle_action, "validate_action", "self, state, action",
    "encoded = action.encode()", "advance = partial", "    return valid\n",
)
public_timestep = stage_of(
    Battle._step_battle_action, "public_timestep", "self, state, valid", "alive = jnp.any",
)
begin_turn = stage_of(
    scheduler.advance_turn, "begin_turn", "state, actions",
    "select = _queue_actions", "resolve = _resolve_queued_action", "    return state, finished_replacement\n",
)
setup_queued = scheduler._prepare_queued_action
complete_queued = scheduler._complete_queued_action
normalize_queued = stage_of(
    scheduler._dispatch_queued_action, "normalize_queued", "b, chosen, player",
    "applied = (chosen.transformation", "return step_action", "    return chosen\n",
)
action_context = stage_of(
    action_engine.step_action, "action_context", "state, player_index",
    "state = state.replace(", "return lax.cond", "    return state\n",
)
action_selection = stage_of(
    action_engine._ordinary_action, "action_selection", "state, action, player_index, switch_committed=True",
    "v = state.volatile_status", "key, state = lax.switch", "    return branch, release\n",
)
finish_turn = stage_of(
    scheduler.advance_turn, "finish_turn", "state, finished_replacement", "finish = _finish_turn",
)


def validate(data, *, env):
    """Validate a typed or legacy action with the public acceptance condition."""
    state, legacy = data
    actions = legacy if isinstance(legacy, BattleAction) else BattleAction.from_legacy(legacy)
    state = state.separate_history()
    if state.event_history.announcements is None:
        state = state.with_transition_events(state.event_history.with_move_announcements())
    valid = validate_action(env, state, actions)
    accepted = valid & (state.phase != Phase.TERMINAL)
    return state, actions, valid, accepted


def start_turn(state, actions):
    """Clear events and execute the normal decision setup."""
    state = state.with_transition_events(EventBuffer.empty())
    return begin_turn(state, actions)


def reject_turn(state, _):
    """Preserve the input when the public step rejects a decision."""
    return state, jnp.bool_(False)


def prepare(data):
    """Apply queue setup or replacement for an accepted decision."""
    state, actions, valid, accepted = data
    state = state.separate_history()
    state, finished_replacement = lax.cond(accepted, start_turn, reject_turn, state, actions)
    return state, finished_replacement, valid, accepted


def setup_action(data):
    """Prepare the normal queued-action context and its acceptance gate."""
    state, finished_replacement, valid, accepted = data
    work = ((state.cursor < 2) | (state.battle.instruct_request.player >= 0))
    work &= accepted & (state.battle.winner < 0) & ~jnp.any(state.acting_player_mask)
    before, context, chosen, *tail = setup_queued(state, enabled=work)
    player, can_act = tail[:2]
    dispatch = normalize_queued(context, chosen, player)
    context = lax.cond(work & can_act, action_context, keep_turn, context, player)
    branch, release = action_selection(context, dispatch, player, switch_committed=True)
    branch = jnp.where(work & can_act & (dispatch.transformation == Transformation.NONE), branch, -1)
    prepared = (before, chosen, *tail)
    metadata = (state.core(), prepared, work, finished_replacement, valid, accepted, dispatch, branch, release)
    return metadata, before[0].key, context


# Extract continuations immediately before and after each large nested call.
# Keep the pause/resume values explicit so a compiled stage cannot inline the
# large callees from other stages.
prepare_attempt = stage_of(action_engine._move_before_checkpoint, "prepare_attempt",
    "key, state, player_idx, index, is_tera, continued", "struggle = ", "key, state = jax.lax.cond(",
    "    return key, state, (index, struggle, selected_move, is_interrupted)\n")
finish_attempt = stage_of(action_engine._move_before_checkpoint, "finish_attempt",
    "key, state, player_idx, index, continued, struggle, selected_move, is_interrupted",
    "key, state = jax.lax.cond(is_interrupted.reshape(()) & continued")

prepare_use = stage_of(execution.move_used, "prepare_use",
    "key, state, attacker_index, move_index, continued, struggle", "key, state = jax.lax.cond(",
    "key, state = _execute_selected_or_called_move",
    "    sleep_talk = ~jnp.asarray(struggle) & ~jnp.asarray(continued) & (move.identifier[0] == 214) & move.implemented[0]\n"
    "    return key, state, sleep_talk\n")
finish_use = stage_of(execution.move_used, "finish_use",
    "key, state, attacker_index, continued, struggle", "v = state.volatile_status")

prepare_call = stage_of(execution._execute_selected_or_called_move, "prepare_call",
    "key, state, player, move_index, sleep_talk, continued", "old_move = ", "key, state = jax.lax.cond(ready & ~failed",
    "    return key, state, (selected, ready, failed, caller_bypass, install, called, slot, original, old_move, old_override)\n")
finish_call = execution._finish_called_move

prepare_dispatch = stage_of(execution.dispatch_selected_move, "prepare_dispatch",
    "key, state, attacker_index, move_index, continued, caller_bypass", "struggle = ",
    "key, state = jax.lax.cond(", "    return key, state, (move, attempted_move, struggle, explosion, ready)\n")
finish_dispatch = stage_of(execution.dispatch_selected_move, "finish_dispatch",
    "key, state, attacker_index, continued, move, attempted_move, struggle, explosion, ready",
    "lock = state.volatile_status.continuation.locked")

prepare_effects = stage_of(routing._apply_move_effects, "prepare_effects",
    "key, state, attacker_index, move", "context = state.event_context",
    "key, state = jax.lax.cond(delayed", "    return key, state, (attacker_index, move, context, delayed)\n")
prepare_accuracy = stage_of(routing._apply_immediate_move, "prepare_accuracy",
    "key, state, attacker_index, move", "state = _remember_hit_type",
    "key, state = jax.lax.cond(ready", "    return key, state, ready, absorption\n")
prepare_hit = stage_of(routing._move_hits, "prepare_hit",
    "key, state, attacker_index, move, absorption", "key, state, move, branch", "key, state = jax.lax.switch",
    "    return key, state, (move, branch, stat, boost_value, forced, parting)\n")
finish_hit = stage_of(routing._move_hits, "finish_hit",
    "key, state, attacker_index, move, branch, forced, parting, ident", "target = 1 - attacker_index")


def _keep_args(*args):
    """Retain the key and state for skipped actions."""
    return args[:2]


def _keep_state(state, *_):
    """Retain state when the effects tail is inapplicable."""
    return state


def _snapshot(key, state):
    """Keep only core leaves in speculative snapshots when writes are gated."""
    return rollback.snapshot(key, state) if CORE_ROLLBACK else (key, state)


def _write_if(state, accepted):
    """Use the final acceptance predicate for writes in this region."""
    return gate_events(state, accepted) if CORE_ROLLBACK else state


def _public_history(state):
    """Drop the lane predicate before returning to shared stage interfaces."""
    return state.replace(events=state.events.history()) if CORE_ROLLBACK else state


def attempt(data):
    """Prepare the attempted action and handle interruptions before spending PP."""
    metadata, key, state = data
    dispatch, branch, continued = metadata[-3:]
    player = metadata[1][2]
    before = _snapshot(key, state)
    state = _write_if(state, branch == 0)
    key, state, attempt_context = prepare_attempt(key, state, player, dispatch.index, False, continued)
    # Compute the attempt speculatively; lanes outside the move branch retain
    # their original state and key for switch, recharge, or no action.
    return metadata, before, key, state, attempt_context


def select_move(data):
    """Prepare PP, caller slots and initial move prerequisites."""
    metadata, before, key, state, attempt_context = data
    index, struggle, selected, interrupted = attempt_context
    _, branch, continued = metadata[-3:]
    player = metadata[1][2]
    key, state = lax.cond(interrupted.reshape(()), partial(action_engine.move_interrupted,
                          move=selected, struggle=struggle), _keep_args, key, state, player, index)
    move_used = (branch == 0) & ~interrupted.reshape(())
    before_use = _snapshot(key, state)
    state = _write_if(state, move_used)
    key, state, sleep_talk = prepare_use(key, state, player, index, continued, struggle)
    key, state, call = prepare_call(key, state, player, index, sleep_talk, continued)
    before_dispatch = _snapshot(key, state)
    state = _write_if(state, move_used & call[1] & ~call[2])
    key, state, dispatch = prepare_dispatch(key, state, player, call[0], continued, call[3])
    call_runs = move_used & call[1] & ~call[2]
    ready = call_runs & dispatch[-1]
    key, state = lax.cond(ready & ~(dispatch[0].implemented[0] | dispatch[2]),
                          routing.move_misses, _keep_args, key, state, player, call[0])
    context = (metadata, before, before_use, before_dispatch, attempt_context, sleep_talk, call, dispatch)
    return context, key, state, ready & (dispatch[0].implemented[0] | dispatch[2])


def route_hit(data):
    """Resolve reflected and delayed moves, then accuracy and hit routing."""
    context, key, state, effects = data
    player = context[0][1][2]
    before_effects = _snapshot(key, state)
    state = _write_if(state, effects)
    key, state, (player, move, event_context, delayed) = prepare_effects(key, state, player, context[-1][0])
    key, state = lax.cond(delayed, routing._schedule_delayed_move, _keep_args, key, state, player, move)
    before_accuracy = _snapshot(key, state)
    state = _write_if(state, effects & ~delayed)
    key, state, ready, absorption = prepare_accuracy(key, state, player, move)
    before_hit = _snapshot(key, state)
    state = _write_if(state, effects & ~delayed & ready)
    key, state, hit = prepare_hit(key, state, player, move, absorption)
    # Use the post-accuracy move for Fling and the routed metadata for hits.
    route = (before_effects, before_accuracy, before_hit, player, move, event_context, delayed, effects, ready, hit)
    return (context, route), key, _public_history(state)


def damage(data):
    """Execute the damage route only for lanes with a successful damage gate."""
    context, key, state = data
    route = context[1]
    player, delayed, effects, ready = route[3], *route[6:9]
    move, branch, stat, boost, _, _ = route[-1]
    selected = effects & ~delayed & ready & (branch == 0)
    key, state = lax.cond(selected, partial(routing.do_damaging_move, hit_loop_eligible=selected),
        routing._skip_hit_effects, key, state, player, move, stat, boost)
    return context, key, state


def status(data):
    """Execute non-forced status handlers for their selected lanes."""
    context, key, state = data
    route = context[1]
    player, delayed, effects, ready = route[3], *route[6:9]
    move, branch, stat, boost, forced, _ = route[-1]
    key, state = lax.cond(effects & ~delayed & ready & (branch == 1) & ~forced, routing._status_move_effects,
        routing._skip_hit_effects, key, state, player, move, stat, boost)
    return context, key, state


def _choose_pair(enabled, updated, old):
    """Select the committed state and PRNG key for the lane."""
    return jax.tree.map(partial(jnp.where, enabled), updated, old)


def _select_hit_history(effects, delayed, ready, current, before_effects, before_accuracy, before_hit):
    """Choose the last surviving history among the three nested rollback gates."""
    index = jnp.select((~effects, delayed, ~ready), (0, 1, 2), default=3)
    return jax.tree.map(partial(lax.select_n, index), before_effects, before_accuracy, before_hit, current)


def _finalize_hit_deferred_history(key, state, before_effects, before_accuracy, before_hit,
                                   player, immediate, event_context, delayed, effects, ready):
    """Select history once after the core rollbacks and the optional Fling event.

    Release can emit at most one item event. Capture it separately because its
    state mutation sits between the inner and outer rollback gates. The release
    helper reads battle fields, not previously recorded history.
    """
    current = state.events
    key, state = rollback.choose_core(ready, (key, state), before_hit)
    state = state.replace(events=empty_pending(1))
    state = lax.cond(effects & ~delayed, routing.release_fling_item, _keep_state,
                     state, player, immediate.flung_item[0])
    pending = state.events
    state = state.replace(events=current)
    key, state = rollback.choose_core(~delayed, (key, state), before_accuracy)
    state = state.replace(event_context=event_context)
    key, state = rollback.choose_core(effects, (key, state), before_effects)
    history = _select_hit_history(effects, delayed, ready, current, before_effects[1].events,
                                  before_accuracy[1].events, before_hit[1].events)
    history = commit_pending(history, pending)
    return key, state.replace(events=history)


def finalize_hit(data):
    """Complete absorption, forced switches, Fling and the event-context restore."""
    context, key, state = data
    move_context, route = context
    before_effects, before_accuracy, before_hit, player, immediate, event_context, delayed, effects, ready, hit = route
    move, branch, stat, boost, forced, parting = hit
    run_hit = effects & ~delayed & ready
    other = jnp.where(run_hit & (branch >= 2), branch - 1, 0)
    key, state = lax.switch(other, (routing._skip_hit_effects, routing.do_stat_boost_from_move,
        routing.do_flash_fire_from_move, routing.do_healing_from_move, routing.is_immune, routing._skip_hit_effects),
        key, state, player, move, stat, boost)
    key, state = lax.cond(run_hit, finish_hit, _keep_args, key, state, player, move,
                          branch, forced, parting, move.identifier[0])
    commit = hit_commit()
    key, state = commit(key, state, before_effects, before_accuracy, before_hit,
                        player, immediate, event_context, delayed, effects, ready)
    return move_context, key, state


def hit_commit():
    """Select the same rollback implementation for plain and forced-switch stages."""
    if CORE_ROLLBACK:
        return _finalize_hit_gated
    return _finalize_hit_deferred_history if EVENT_ROLLBACK else _finalize_hit_original


_finalize_hit_gated = rollback.finalize_hit


def _finalize_hit_original(key, state, before_effects, before_accuracy, before_hit,
                           player, immediate, event_context, delayed, effects, ready):
    """Apply each original rollback gate to the entire state and key."""
    key, state = _choose_pair(ready, (key, state), before_hit)
    state = lax.cond(effects & ~delayed, routing.release_fling_item, _keep_state, state, player, immediate.flung_item[0])
    key, state = _choose_pair(~delayed, (key, state), before_accuracy)
    state = state.replace(event_context=event_context)
    key, state = _choose_pair(effects, (key, state), before_effects)
    return key, state


def finalize_move(data):
    """Restore caller slots, finish the attempt and commit the selected action."""
    context, key, state = data
    metadata, before, before_use, before_dispatch, attempt_context, sleep_talk, call, dispatch = context
    _, branch, continued = metadata[-3:]
    player = metadata[1][2]
    index, struggle, selected_move, interrupted = attempt_context
    selected, ready, failed, _, install, called, slot, original, old_move, old_override = call
    choose = rollback.choose_core if CORE_ROLLBACK else _choose_pair
    move_used = (branch == 0) & ~interrupted.reshape(())
    state = _write_if(state, move_used & ready & ~failed)
    key, state = finish_dispatch(key, state, player, continued, *dispatch)
    key, state = choose(ready & ~failed, (key, state), before_dispatch)
    state = _write_if(state, move_used)
    key, state = finish_call(key, state, player, selected, ready, install, called, slot, original,
                             old_move, old_override, sleep_talk)
    key, state = finish_use(key, state, player, continued, struggle)
    key, state = choose(~interrupted.reshape(()), (key, state), before_use)
    state = _write_if(state, branch == 0)
    key, state = finish_attempt(key, state, player, index, continued, struggle, selected_move, interrupted)
    key, state = choose(branch == 0, (key, state), before)
    return metadata, key, _public_history(state)


def dispatch_other(data):
    """Execute switch or recharge and apply the normal post-action checkpoint."""
    metadata, key, battle = data
    state, prepared, work, finished_replacement, valid, accepted, dispatch, branch, _ = metadata
    current, chosen, player, can_act, original, dancing, bound_slot, continuation_id, instructed = prepared
    switch = partial(action_engine._execute_switch_callback, player_index=player, action=dispatch)
    recharge = partial(action_engine._spend_recharge_callback, player_index=player)
    key, battle = lax.cond(branch == 1, switch, scheduler._keep_key_state, key, battle)
    key, battle = lax.cond(branch == 2, recharge, scheduler._keep_key_state, key, battle)
    key, battle = lax.cond((branch >= 0) & (branch < 2), action_engine._action_checkpoint,
                           scheduler._keep_key_state, key, battle)
    completed = (current, key, battle, chosen, player, can_act, original, dancing,
                 bound_slot, continuation_id, instructed)
    return state, completed, work, finished_replacement, valid, accepted


def accept_action(args, _):
    """Commit the normal queued-action aftermath."""
    return complete_queued(*args)


def reject_action(completed, state):
    """Restore the original core with the unchanged live event history."""
    history = completed[2].events
    return state.with_transition_events(history)


def retire_action(data):
    """Apply follow-ups and reveal updates for active queued actions."""
    state, completed, work, finished_replacement, valid, accepted = data
    state = lax.cond(work, accept_action, reject_action, completed, state)
    return state, finished_replacement, valid, accepted


def keep_turn(state, _):
    """Keep the state and event history for a rejected decision."""
    return state


def finish(data):
    """Resolve the usual residual conditions and reveal active slots."""
    state, finished_replacement, valid, accepted = data
    state = lax.cond(accepted, finish_turn, keep_turn, state, finished_replacement)
    return state, valid, accepted


def observe(data, *, env):
    """Construct the normal public result and its accepted-decision count."""
    state, valid, accepted = data
    state, timestep = public_timestep(env, state, valid)
    return state, timestep, accepted.astype(jnp.int32)


def current_rss_mib():
    """Measure resident host memory without resetting the high-water guard."""
    line = next(x for x in Path("/proc/self/status").read_text().splitlines() if x.startswith("VmRSS:"))
    return int(line.split()[1]) / 1024


def clean_frontend():
    """Release caches while keeping strongly held lowered and compiled objects."""
    jax.clear_caches()
    gc.collect()
    ctypes.CDLL(None).malloc_trim(0)


def to_host(tree):
    """Expose PRNG key bits for exact comparison of every output leaf."""
    def leaf(value):
        if jax.dtypes.issubdtype(value.dtype, jax.dtypes.prng_key):
            return jax.device_get(jax.random.key_data(value))
        return jax.device_get(value)
    return jax.tree.map(leaf, tree)


def reference(fixtures, env, *, cpu):
    """Evaluate the unchanged public step without a monolithic compilation."""
    with jax.default_device(cpu), jax.disable_jit():
        outputs = []
        for state, action in fixtures:
            after, timestep = env.step(state, action)
            accepted = (state.phase != Phase.TERMINAL) & ~timestep.extras["invalid_action"]
            outputs.append((after, timestep, accepted.astype(jnp.int32)))
        return to_host(stack(outputs))


def check_reference(actual, expected):
    """Require parity for each state, observation, event and PRNG leaf."""
    actual = to_host(actual)
    assert jax.tree.structure(actual) == jax.tree.structure(expected)
    leaves = list(zip(jax.tree.leaves(actual), jax.tree.leaves(expected), strict=True))
    for index, (value, golden) in enumerate(leaves):
        if np.issubdtype(golden.dtype, np.inexact):
            np.testing.assert_allclose(value, golden, rtol=1e-5, atol=1e-6, err_msg=f"leaf {index}")
        else:
            np.testing.assert_array_equal(value, golden, err_msg=f"leaf {index}")
    return len(leaves)


def _event_block(value):
    """Recognize both the internal event log and the two player views."""
    return isinstance(value, (EventBuffer, TransitionEvents))


def _project_events(block):
    """Project a full host oracle onto the diagnostic event layout."""
    if not _event_block(block):
        return block
    if not RECORD_EVENTS:
        return ()
    axis = block.count.ndim
    projected = jax.tree.map(
        lambda x: x[(slice(None),) * axis + (slice(CAPACITY),)] if x.ndim > axis else x,
        block)
    if isinstance(block, EventBuffer):
        projected = projected.replace(announcements=resize_move_announcements(block.announcements, CAPACITY))
    return projected.replace(count=np.minimum(block.count, CAPACITY),
                             overflow=block.overflow | (block.count > CAPACITY))


def check_diagnostic_reference(actual, expected):
    """Compare retained rows and both views, checking all other leaves strictly."""
    actual = to_host(actual)
    events = actual[0].event_history
    baseline = expected[0].event_history
    canonical = events
    if PACKED_EVENTS:
        # Decode only after transfer. Player views are already in public form.
        canonical = canonical.replace(data=unpack_data(events.data))
    if baseline.announcements is None:
        # Older archived oracles compare stored rows and observable state.
        canonical = canonical.replace(announcements=None)
    actual = (actual[0].with_transition_events(canonical), *actual[1:])
    expected = (expected[0].separate_history(), *expected[1:])
    counts = np.asarray(events.count).reshape(-1)
    distinct, frequencies = np.unique(counts, return_counts=True)
    metrics = {"capacity": CAPACITY, "recording": RECORD_EVENTS,
               "storage_columns": events.data.shape[-1], "packed": PACKED_EVENTS,
               "max_count": int(counts.max(initial=0)),
               "count_histogram": {str(int(k)): int(v) for k, v in zip(distinct, frequencies, strict=True)},
               "overflow_lanes": int(np.count_nonzero(events.overflow)),
               "reference_max_count": int(np.asarray(baseline.count).max(initial=0)),
               "full_event_parity": RECORD_EVENTS and CAPACITY == 128}
    if not RECORD_EVENTS:
        if np.any(counts) or metrics["overflow_lanes"] or np.any(actual[1].observation.transitions.count):
            raise AssertionError("Disabled event producers emitted events")
        actual = jax.tree.map(_project_events, actual, is_leaf=_event_block)
    if not metrics["full_event_parity"]:
        expected = jax.tree.map(_project_events, expected, is_leaf=_event_block)
    return check_reference(actual, expected), metrics


def repeat_lanes(tree, width, fixture_count):
    """Index a stacked fixture bank in the same order as the cyclic batch."""
    indices = np.arange(width, dtype=np.int32) % fixture_count
    return jax.tree.map(lambda leaf: leaf[indices], tree)


def batch_stage(*leaves, function, input_tree, output_trees, mapping):
    """Compile one stage with the chosen batch transform and flat leaves."""
    inputs = jax.tree.unflatten(input_tree, leaves)
    result = jax.vmap(function)(inputs) if mapping == "vmap" else lax.map(function, inputs)
    result_leaves, result_tree = jax.tree.flatten(result)
    output_trees.append(result_tree)
    return tuple(result_leaves)


def step_stages(env):
    """Build the fixed entry, queued-action and exit stage sequences."""
    return (
        (partial(validate, env=env), prepare),
        (setup_action, attempt, select_move, route_hit, damage, status,
         finalize_hit, finalize_move, dispatch_other, retire_action),
        (finish, partial(observe, env=env)),
    )


def compile_stages(stages, *, options, report, arguments, archive=None, lower_stage=None, stage_pool=None):
    """Compile the full graph one stage at a time with live GPU intermediates."""
    checkpoint = getattr(options, "checkpoint", None)
    executables = []
    values, tree = jax.tree.flatten(arguments)
    for group in stages:
        compiled = []
        for function in group:
            name = getattr(function, "func", function).__name__
            if stage_pool is not None:
                if archive is not None:
                    raise ValueError("Cannot archive shared stage adapters")
                shared = stage_pool.lookup(name, tree, values)
                if shared is not None:
                    executable, tree, row = shared
                    report["stages"][name] = row
                    compiled.append((name, executable))
                    values = jax.block_until_ready(executable(*values))
                    if name == "setup_action":
                        values = values[:-1]
                    if checkpoint:
                        checkpoint("stage_pool_ready", stage=name, **row)
                    continue
            if checkpoint:
                checkpoint("stage_lower_start", stage=name)
            start = time.perf_counter()
            adapter = None
            if lower_stage:
                lowered, tree, adapter = lower_stage(name, function, values, tree)
            else:
                output_trees = []
                mapped = partial(batch_stage, function=function, input_tree=tree,
                                 output_trees=output_trees, mapping=options.mapping)
                lowered = jax.jit(mapped).lower(*values)
                tree = output_trees[-1]
            row = {"trace_and_lower_seconds": time.perf_counter() - start}
            stablehlo = lowered.as_text().encode()
            row.update(stablehlo_bytes=len(stablehlo), stablehlo_sha256=hashlib.sha256(stablehlo).hexdigest())
            del stablehlo
            report["stages"][name] = row
            clean_frontend()
            row["rss_before_compile_mib"] = current_rss_mib()
            _report(report, options.output, f"{name}_lowered")
            if checkpoint:
                checkpoint("stage_lower_end", stage=name)
            events = getattr(options, "cache_events", None)
            before = events.copy() if events is not None else None
            start = time.perf_counter()
            executable = lowered.compile()
            row["backend_compile_seconds"] = time.perf_counter() - start
            if before is not None:
                row["cache_events"] = dict(events - before)
            memory = executable.memory_analysis()
            if memory is not None:
                row["memory_bytes"] = {
                    name_: getattr(memory, name_) for name_ in (
                        "argument_size_in_bytes", "output_size_in_bytes",
                        "temp_size_in_bytes", "alias_size_in_bytes")
                }
            row["peak_rss_mib"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024
            _report(report, options.output, f"{name}_compiled")
            if archive is not None:
                with (archive / f"{name}.pickle").open("wb") as file:
                    pickle.dump(serialize_executable.serialize(executable), file, protocol=5)
            if adapter:
                executable = partial(adapter, executable)
            if stage_pool is not None:
                stage_pool.store(name, executable, tree)
            compiled.append((name, executable if archive is None else None))
            values = jax.block_until_ready(executable(*values))
            if checkpoint:
                checkpoint("stage_warmed", stage=name, compiler_bytes=row.get("memory_bytes"),
                           output_leaves=[dict(shape=list(v.shape), dtype=str(v.dtype),
                                               bytes=int(v.size * v.dtype.itemsize)) for v in values])
            if adapter and name == "setup_action":
                # The scheduler consumes this scalar separately at replay time.
                values = values[:-1]
            del lowered, executable
            clean_frontend()
        executables.append(tuple(compiled))
    return executables, tree


def archive_metadata(device, options):
    """Describe the fixture and GPU target bound to the executable archive."""
    return (device.device_kind, device.client.platform_version, jax.__version__,
            options.mapping, options.batch_size, options.workload,
            os.environ.get("XLA_FLAGS", ""), os.environ.get("HSA_OVERRIDE_GFX_VERSION"))


def load_stages(archive, *, device, options):
    """Reload executable files from a locally generated benchmark archive."""
    with (archive / "manifest.pickle").open("rb") as file:
        metadata, groups, tree = pickle.load(file)
    if metadata != archive_metadata(device, options):
        raise ValueError("The executable archive requires the original device and benchmark configuration")
    loaded = []
    for group in groups:
        compiled = []
        for name in group:
            with (archive / f"{name}.pickle").open("rb") as file:
                package = pickle.load(file)
            executable = serialize_executable.deserialize_and_load(
                *package, backend=device.client, execution_devices=(device,))
            compiled.append((name, executable))
        loaded.append(tuple(compiled))
    return loaded, tree


def invoke(arguments, order, *, annotation=None):
    """Submit the full step on one device without intermediate host waits."""
    values = jax.tree.leaves(arguments)
    for name, executable in order:
        if annotation is not None:
            with annotation("ninjax.stage." + name):
                values = executable(*values)
        else:
            values = executable(*values)
    return values


def profile_windows(arguments, order, annotation, invocations):
    """Give both profilers the same synchronized, warmed measurement windows."""
    for _ in range(invocations):
        with annotation("ninjax.warmed_invocation"):
            output = invoke(arguments, order, annotation=annotation)
            with annotation("ninjax.result_wait"):
                jax.block_until_ready(output)


def profile_optimized(run, options):
    """Trace warmed queue passes, including host gates, outside the timing windows."""
    annotation = jax.profiler.TraceAnnotation
    with jax.profiler.trace(str(options.profile_dir), create_perfetto_trace=True):
        for _ in range(options.profile_invocations):
            with annotation("ninjax.warmed_invocation"):
                outputs = [run(annotate=annotation) for _ in range(options.inflight)]
                with annotation("ninjax.result_wait"):
                    jax.block_until_ready(outputs)
                del outputs


def profile_jax(arguments, order, *, options):
    """Collect a JAX Perfetto timeline outside throughput timing."""
    profiler_options = jax.profiler.ProfileOptions()
    profiler_options.python_tracer_level = 0
    profiler_options.host_tracer_level = 1
    profiler_options.enable_hlo_proto = False
    with jax.profiler.trace(str(options.profile_dir), create_perfetto_trace=True,
                            profiler_options=profiler_options):
        profile_windows(arguments, order, jax.profiler.TraceAnnotation, options.profile_invocations)


@contextmanager
def roctx_range(library, name):
    """Mark one range in the native ROCm profiler."""
    if library.roctxRangePushA(name.encode()) < 0:
        raise RuntimeError(f"Could not start ROCtx range {name}")
    try:
        yield
    finally:
        library.roctxRangePop()


def profile_rocprof(arguments, order, *, options):
    """Record warmed ranges for rocprofv3 --selected-regions."""
    library = ctypes.CDLL(os.environ.get(
        "NINJAX_ROCTX_LIBRARY", "/opt/rocm/lib/librocprofiler-sdk-roctx.so"))
    library.roctxRangePushA.argtypes = (ctypes.c_char_p,)
    library.roctxRangePop.argtypes = ()
    library.roctxProfilerResume.argtypes = (ctypes.c_uint64,)
    library.roctxProfilerPause.argtypes = (ctypes.c_uint64,)
    if library.roctxProfilerResume(0) != 0:
        raise RuntimeError("ROCtx could not resume profiling")
    try:
        profile_windows(arguments, order, partial(roctx_range, library), options.profile_invocations)
    finally:
        library.roctxProfilerPause(0)


def watch_stage_progress(report, output):
    """Limit each preparation, compile, or runtime phase to ten minutes."""
    phase = report["phase"]
    started = time.monotonic()
    while True:
        time.sleep(.25)
        if report["phase"] != phase:
            phase = report["phase"]
            started = time.monotonic()
        elif time.monotonic() - started >= STAGE_TIMEOUT_SECONDS:
            try:
                _report({**report, "last_completed_phase": phase}, output, "stage_timeout")
            finally:
                os._exit(124)


def main(*, schedule_builder=None, argv=None):
    """Measure full-step parity, cold backend RSS and synchronized runtime."""
    archive_parser = argparse.ArgumentParser(add_help=False)
    archive_mode = archive_parser.add_mutually_exclusive_group()
    archive_mode.add_argument("--save-stages", type=Path)
    archive_mode.add_argument("--load-stages", type=Path)
    archive_parser.add_argument("--roctx-profile", action="store_true")
    archive_parser.add_argument("--release-buffers", action="store_true")
    archive_parser.add_argument("--timing-repeats", type=int, default=1)
    references = archive_parser.add_mutually_exclusive_group()
    references.add_argument("--save-reference", type=Path)
    references.add_argument("--load-reference", type=Path)
    archive_options, remaining = archive_parser.parse_known_args(argv)
    options = _arguments(remaining)
    options.release_buffers = archive_options.release_buffers
    options.timing_repeats = archive_options.timing_repeats
    if options.timing_repeats < 1 or (options.release_buffers and not schedule_builder):
        raise ValueError("Require positive timing repeats and an optimized schedule for buffer release")
    if options.target != "step" or options.mapping == "scalar" or options.horizon != 1:
        raise ValueError("Use --target step --mapping {vmap,map} --horizon 1")
    if options.stage != ("compile" if archive_options.save_stages else "run") or options.branch_samples:
        raise ValueError("Use --stage compile with --save-stages, or --stage run to measure the full decision")
    if archive_options.roctx_profile and (options.profile_dir is None or options.stage != "run"):
        raise ValueError("Use --roctx-profile with --profile-dir under rocprofv3 --selected-regions")
    if schedule_builder and (options.mapping != "vmap" or archive_options.roctx_profile or
                             archive_options.save_stages or archive_options.load_stages):
        raise ValueError("Fresh optimized runs require vmap without archives or ROCtx")
    resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
    if options.cpu_count:
        os.sched_setaffinity(0, sorted(os.sched_getaffinity(0))[:options.cpu_count])
    jax.config.update("jax_enable_compilation_cache", False)
    configuration = {key: str(value) if isinstance(value, Path) else value for key, value in vars(options).items()}
    report = {"configuration": configuration, "xla_flags": os.environ.get("XLA_FLAGS", ""),
              "hsa_override_gfx_version": os.environ.get("HSA_OVERRIDE_GFX_VERSION"),
              "persistent_cache_enabled": bool(jax.config.jax_enable_compilation_cache),
              "jax_version": jax.__version__, "stages": {}, "affinity": sorted(os.sched_getaffinity(0)),
              "stage_timeout_seconds": STAGE_TIMEOUT_SECONDS}
    report["archive_mode"] = {key: str(value) for key, value in vars(archive_options).items()
                              if isinstance(value, Path)}
    if options.profile_dir:
        report["profile_backend"] = "rocprofv3" if archive_options.roctx_profile else "jax"
    _report(report, options.output, "starting")
    Thread(target=watch_stage_progress, args=(report, options.output), daemon=True).start()
    if options.rss_limit_mib:
        Thread(target=_watch_rss, args=(options.rss_limit_mib, report, options.output), daemon=True).start()
    cpu = jax.devices("cpu")[0]
    backend = None if options.backend == "auto" else options.backend
    device = jax.devices(backend)[options.device_index]
    report.update(device_kind=device.device_kind, backend=device.platform, platform_version=device.client.platform_version)
    env = Battle()
    with jax.default_device(cpu):
        scenarios, fixtures = _cases(options)
        fixtures = fixtures[:options.batch_size]
        # Assemble the bank once so high widths do not compile a stack with
        # thousands of repeated operands for every input leaf.
        arguments = jax.device_put(repeat_lanes(stack(fixtures), options.batch_size, len(fixtures)), device)
    jax.block_until_ready(arguments)
    report["scenario_cycle"] = scenarios
    _report(report, options.output, "fixture_ready")
    clean_frontend()

    stages = step_stages(env)
    with jax.default_device(device):
        if archive_options.save_stages is not None:
            archive = archive_options.save_stages
            archive.mkdir(parents=True)
            compiled, tree = compile_stages(stages, options=options, report=report, arguments=arguments, archive=archive)
            groups = tuple(tuple(name for name, _ in group) for group in compiled)
            with (archive / "manifest.pickle").open("wb") as file:
                pickle.dump((archive_metadata(device, options), groups, tree), file, protocol=5)
            _report(report, options.output, "archived")
            return
        if schedule_builder:
            run, tree = schedule_builder(stages, arguments, options, report)
        else:
            if archive_options.load_stages is not None:
                compiled, tree = load_stages(archive_options.load_stages, device=device, options=options)
                _report(report, options.output, "loaded")
            else:
                compiled, tree = compile_stages(stages, options=options, report=report, arguments=arguments)
            entry, queued, exit_ = compiled
            order = (*entry, *(queued * 6), *exit_)
            report["executables_per_invocation"] = len(order)
            run = partial(invoke, arguments, order)
        started = time.perf_counter()
        if schedule_builder:
            report["queue_audit"] = []
            warm = jax.block_until_ready(run(audit=report["queue_audit"]))
        else:
            warm = jax.block_until_ready(run())
        report["warmup_seconds"] = time.perf_counter() - started
        report["allocator_after_warmup"] = device.memory_stats()
        _report(report, options.output, "warmed")
        clean_frontend()
        # The batch repeats the scenario bank. Evaluate each scalar fixture once.
        if archive_options.load_reference:
            with archive_options.load_reference.open("rb") as file:
                saved_scenarios, saved_count, reference_output = pickle.load(file)
            if saved_scenarios != scenarios or saved_count != len(fixtures):
                raise ValueError("Reference fixture bank differs from current workload")
        else:
            reference_output = reference(fixtures, env, cpu=cpu)
            if archive_options.save_reference:
                if PACKED_EVENTS or CAPACITY != 128 or not RECORD_EVENTS:
                    raise ValueError("Reference must use the full original event layout")
                with archive_options.save_reference.open("wb") as file:
                    pickle.dump((scenarios, len(fixtures), reference_output), file, protocol=5)
        expected = repeat_lanes(reference_output, options.batch_size, len(fixtures))
        actual = jax.tree.unflatten(tree, warm)
        if archive_options.load_reference or archive_options.save_reference:
            report["parity_leaves"], report["event_diagnostics"] = check_diagnostic_reference(actual, expected)
        else:
            report["parity_leaves"] = check_reference(actual, expected)
        del actual, reference_output
        clean_frontend()
        accepted = int(np.sum(jax.device_get(warm[-1])))
        if options.release_buffers:
            del warm, expected
        report["allocator_before_latency"] = device.memory_stats()
        _report(report, options.output, "parity_checked")
        samples = []
        for _ in range(options.latency_samples):
            start = time.perf_counter()
            jax.block_until_ready(run())
            samples.append(time.perf_counter() - start)
        report["synchronized_latency_ms"] = _latency(samples)
        report["synchronized_latency_samples_seconds"] = samples
        _report(report, options.output, "latency_sampled")
        is_rocm = "rocm" in device.client.platform_version.lower() or device.platform == "rocm"
        vendor = "amd" if is_rocm else "nvidia"
        telemetry = GpuTelemetry(backend=vendor, device_index=options.device_index,
                                 pci_bus_id=options.gpu_pci_id, interval_seconds=options.telemetry_interval)
        gpu = device.platform != "cpu"
        if gpu:
            telemetry.start()
        try:
            windows, elapsed = [], 0.0
            report["throughput_repeats"] = []
            for _ in range(options.timing_repeats):
                durations, seconds = _throughput(run, options.seconds, options.inflight)
                windows.extend(durations)
                elapsed += seconds
                report["throughput_repeats"].append({
                    "seconds": seconds, "windows": len(durations),
                    "accepted_per_second": len(durations) * options.inflight * accepted / seconds,
                })
        finally:
            if gpu:
                report["gpu_telemetry"] = telemetry.stop()
        calls = len(windows) * options.inflight
        report["throughput"] = {"work_unit": "battle_decision", "active_units_per_invocation": accepted,
                                "scheduled_units_per_invocation": options.batch_size, "invocations": calls,
                                "elapsed_seconds": elapsed, "work_units_per_second": calls * accepted / elapsed}
        report["throughput_window_seconds"] = windows
        report["allocator_after_timing"] = device.memory_stats()
        _report(report, options.output, "timed")
        if options.profile_dir:
            if schedule_builder:
                profile_optimized(run, options)
            else:
                profile = profile_rocprof if archive_options.roctx_profile else profile_jax
                profile(arguments, order, options=options)
            report["profile_dir"] = str(options.profile_dir)
    _report(report, options.output, "complete")


if __name__ == "__main__":
    main()
