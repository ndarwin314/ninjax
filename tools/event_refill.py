"""Continuously replace finished battles in a fixed-width experiment."""
from collections import Counter
from contextlib import nullcontext
import json
import os
from time import perf_counter

import jax
import jax.numpy as jnp
import numpy as np

from ninjax.battle.types import Phase
from ninjax.records.events import CAPACITY
from tools.event_recovery import recover
from tools.event_staged_runner import compile_runner
from tools.event_study import POLICIES, summarize
from tools.event_team_bank import gather_teams
from tools.event_rollout_common import CAPS, SCHEDULE_IDS, check_first, initialize, record, select
from tools.phase_six_pool import RollingPool


@jax.jit
def replace_lanes(original, updates, positions, enabled):
    """Scatter new battles while preserving padded and duplicate positions."""
    width = jax.tree.leaves(original)[0].shape[0]
    target = jnp.where(enabled, positions, width)
    return jax.tree.map(lambda x, y: x.at[target].set(y, mode="drop"), original, updates)


def initialize_pool(bank, start, games, chunk, seed):
    """Cache initial states on the host without reserving rollout VRAM."""
    blocks = []
    for offset in range(start, games, chunk):
        ids = np.arange(offset, min(offset + chunk, games), dtype=np.int32)
        padded = np.pad(ids, (0, chunk - len(ids)))
        state = initialize(gather_teams(bank, padded), padded, seed)
        leaves, tree = jax.tree.flatten(state)
        key_impls = [jax.random.key_impl(leaf) if jax.dtypes.issubdtype(leaf.dtype, jax.dtypes.prng_key)
                     else None for leaf in leaves]
        blocks.append(jax.device_get([jax.random.key_data(leaf) if impl is not None else leaf
                                      for leaf, impl in zip(leaves, key_impls, strict=True)]))
    if not blocks:
        return None
    return tree, key_impls, [np.concatenate(parts) for parts in zip(*blocks, strict=True)]


def gather_pool(pool, indices):
    """Transfer selected host states, reconstructing typed RNG keys."""
    tree, key_impls, leaves = pool
    selected = jax.device_put([leaf[indices] for leaf in leaves])
    return tree.unflatten([jax.random.wrap_key_data(leaf, impl=impl) if impl is not None else leaf
                           for leaf, impl in zip(selected, key_impls, strict=True)])


def collect_refill(options, bank, games, seed, *, runner_factory=compile_runner, observe_input=None,
                   observe_batches=None):
    """Collect complete games with fixed-size reset and immediate lane refill.

    An optional experiment observer receives pre-step inputs and lane coordinates.
    Its screening and capture time is excluded from continuous rollout timing.
    The per-shard overhead report records host-clock intervals independently.
    Trace assembly and profiling hooks occur within rollout timing where they
    already did before instrumentation. Concurrent shard durations overlap.
    """
    width = options.width
    steady_batches = getattr(options, 'steady_batches', None)
    if steady_batches is not None and (steady_batches < 1 or games < width):
        raise ValueError('Steady measurement requires positive batches and at least width games')
    started = perf_counter()
    overhead = dict(setup=0.0, pool_initialization=0.0, state_initialization=0.0,
                    runner_factory=0.0, auxiliary_warmup=0.0, warm_step=0.0,
                    parity_check=0.0, start_barrier=0.0, end_barrier=0.0,
                    observer=0.0, batch_hook=0.0, trace_assembly=0.0,
                    trace_serialization=0.0, report_preparation=0.0)
    chunk = options.refill_chunk
    game_start = getattr(options, 'game_start', 0)
    if game_start < 0 or games < 1:
        raise ValueError('game_start must be nonnegative and games positive')
    game_end = game_start + games
    ids = np.arange(game_start, game_start + width, dtype=np.int32)
    active = ids < game_end
    ids = np.where(active, ids, 0)
    next_id = min(game_start + width, game_end)
    pool_start = next_id
    if getattr(options, 'async_pool', False) and getattr(options, 'preinitialize', False):
        raise ValueError('async_pool and preinitialize are mutually exclusive')
    pool_started = perf_counter()
    pool = (initialize_pool(bank, pool_start, game_end, chunk, seed)
            if getattr(options, 'preinitialize', False) else None)
    pool_seconds = perf_counter() - pool_started if pool is not None else 0.0
    overhead['pool_initialization'] = pool_seconds
    rolling_pool = None
    if getattr(options, 'async_pool', False):
        rolling_pool = RollingPool(bank, pool_start, game_end, chunk, seed,
                                   getattr(options, 'async_pool_chunks', 4))
    barrier = getattr(options, 'start_barrier', None)
    batch_hook = getattr(options, 'batch_hook', None)
    collect_timing = getattr(options, 'collect_host_timing', False)
    defer_refill = getattr(options, "defer_refill", False)
    markers = [] if getattr(options, "host_markers", False) else None
    scope = jax.profiler.TraceAnnotation if getattr(options, "annotate_host", False) else nullcontext
    selection_seconds = readback_seconds = 0.0
    timed_start = timed_end = None
    tail_width = getattr(options, 'tail_width', None)
    policies = SCHEDULE_IDS[ids % len(SCHEDULE_IDS)]
    steps = np.zeros(width, np.int32)
    initial_started = perf_counter()
    overhead['setup'] = initial_started - started - pool_seconds
    state, legal, tera = initialize(gather_teams(bank, ids), ids, seed)
    counts = {name: Counter() for name in POLICIES}
    batches, trace, trace_ids, trace_steps = [], [], [], []
    total = replayed = replay_batches = 0
    jax.block_until_ready((state, legal, tera))
    overhead['state_initialization'] = perf_counter() - initial_started
    excluded_seconds = overhead['state_initialization'] + pool_seconds
    replay_seconds = refill_seconds = 0.0
    run = None
    parity = None
    draining = False
    iteration = 0
    lane_slots = 0
    tail_batches = 0
    profile_steps = ({int(value) for value in os.environ.get('NINJAX_REALISTIC_PROFILE_STEPS', '').split(',')
                      if value} if os.environ.get('NINJAX_REALISTIC_PROFILE_DIR') else set())
    diagnostics = []
    batch_seconds = [] if getattr(options, 'measure_batch_latency', False) else None
    try:
        while active.any():
            if tail_width and next_id == game_end and active.size > tail_width and active.sum() <= tail_width:
                positions = np.flatnonzero(active)
                positions = np.pad(positions, (0, tail_width - len(positions)), constant_values=positions[0])
                enabled = np.arange(tail_width) < active.sum()
                state, legal, tera = jax.tree.map(lambda leaf: leaf[positions], (state, legal, tera))
                ids, policies, steps, active = ids[positions], policies[positions], steps[positions], enabled
                run = None
            lane_slots += active.size
            tail_batches += active.size != width
            if steady_batches is not None and not active.all():
                raise RuntimeError('Team suite exhausted during steady measurement')
            if batch_hook is not None and (iteration or barrier is None):
                hook_started = perf_counter()
                batch_hook(iteration, active)
                overhead['batch_hook'] += perf_counter() - hook_started
            select_started = perf_counter()
            excluded_before = excluded_seconds
            with scope("ninjax.host_select"):
                action = select(state, legal, tera, ids, policies, seed, steps)
            if collect_timing and (barrier is None or iteration):
                selection_seconds += perf_counter() - select_started
            profile = iteration in profile_steps
            if profile:
                jax.block_until_ready(action)
                policy_seconds = perf_counter() - select_started
            if run is None:
                compile_started = select_started
                report_name = 'compile.json' if iteration == 0 else 'compile-tail.json'
                factory_started = perf_counter()
                run = runner_factory(state, action, options.output / report_name)
                overhead['runner_factory'] += perf_counter() - factory_started
                # Stage compilation clears JAX caches. Warm auxiliary kernels afterwards.
                warm_started = perf_counter()
                warm_ids = np.zeros(chunk, np.int32)
                updates = initialize(gather_teams(bank, warm_ids), warm_ids, seed)
                warm = replace_lanes((state, legal, tera), updates, jnp.zeros(chunk, jnp.int32),
                                     jnp.zeros(chunk, bool))
                jax.block_until_ready((warm, select(state, legal, tera, ids, policies, seed, steps)))
                del warm, updates
                overhead['auxiliary_warmup'] += perf_counter() - warm_started
                excluded_seconds += perf_counter() - compile_started
                if iteration == 0:
                    if barrier is not None:
                        parity_started = perf_counter()
                        warm_after, warm_timestep, warm_accepted = run(state, action)
                        jax.block_until_ready((warm_after, warm_timestep, warm_accepted))
                        overhead['warm_step'] += perf_counter() - parity_started
                        check_started = perf_counter()
                        parity = check_first((state, action), (warm_after, warm_timestep, warm_accepted))
                        overhead['parity_check'] += perf_counter() - check_started
                        del warm_after, warm_timestep, warm_accepted
                        excluded_seconds += perf_counter() - parity_started
                        wait_started = perf_counter()
                        barrier.wait()
                        elapsed = perf_counter() - wait_started
                        overhead['start_barrier'] += elapsed
                        excluded_seconds += elapsed
                    timed_start = perf_counter()
                    if barrier is not None:
                        excluded_before = excluded_seconds
                        if batch_hook is not None:
                            hook_started = perf_counter()
                            batch_hook(iteration, active)
                            overhead['batch_hook'] += perf_counter() - hook_started
                        select_started = perf_counter()
                        action = select(state, legal, tera, ids, policies, seed, steps)
                        if collect_timing:
                            selection_seconds += perf_counter() - select_started
                    if rolling_pool is not None:
                        rolling_pool.start_worker()
            if observe_input is not None and (observe_batches is None or iteration in observe_batches):
                jax.block_until_ready(action)
                observe_started = perf_counter()
                observe_input(iteration, (state, action), (legal, tera), ids, steps, active, run)
                elapsed = perf_counter() - observe_started
                overhead['observer'] += elapsed
                excluded_seconds += elapsed
            dispatch_started = perf_counter() if markers is not None else None
            after, timestep, accepted = run(state, action)
            readback_started = perf_counter()
            with scope("ninjax.host_readback"):
                occupied, overflow, terminal, valid, encoded, transformations = jax.device_get((
                    after.event_history.count, after.event_history.overflow, after.phase == Phase.TERMINAL,
                    accepted.astype(bool), action.encode(), action.transformation))
            if markers is not None:
                marker = dict(batch=iteration, active=int(active.sum()), select=select_started,
                              dispatch=dispatch_started, readback=readback_started, received=perf_counter(),
                              replacements=0)
            if collect_timing:
                readback_seconds += perf_counter() - readback_started
            if profile:
                diagnostics.append(dict(batch=iteration, active=int(active.sum()), policy_seconds=policy_seconds,
                                        readback_seconds=perf_counter() - readback_started,
                                        refill_before=refill_seconds))
            trace_started = perf_counter()
            trace_ids.append(ids.copy() if len(ids) == width else np.pad(ids, (0, width - len(ids))))
            trace_steps.append(steps.copy() if len(steps) == width else np.pad(steps, (0, width - len(steps))))
            trace.append(np.column_stack((active, occupied, overflow, encoded, transformations)).astype(np.uint8))
            overhead['trace_assembly'] += perf_counter() - trace_started
            if np.any(active & (~valid | ((CAPACITY not in (24, 32)) & overflow))):
                np.savez_compressed(options.output / 'failure.npz', ids=trace_ids,
                                    steps=trace_steps, trace=trace, accepted=valid)
                raise RuntimeError(f'Invalid decision or overflow at iteration {iteration}')
            if iteration == 0 and parity is None:
                parity_started = perf_counter()
                parity = check_first((state, action), (after, timestep, accepted))
                elapsed = perf_counter() - parity_started
                overhead['parity_check'] += elapsed
                excluded_seconds += elapsed
            indices = np.flatnonzero(active & overflow)
            if indices.size:
                replay_start = perf_counter()
                try:
                    after, timestep, full_counts = recover(state, action, after, timestep, indices,
                        options.output / f'replay-refill-{iteration}.pickle')
                except Exception:
                    np.savez_compressed(options.output / 'failure.npz', ids=trace_ids,
                                        steps=trace_steps, trace=trace, accepted=valid)
                    raise
                occupied = occupied.copy()
                occupied[indices] = full_counts
                trace[-1][indices, 1] = full_counts
                terminal = np.asarray(after.phase == Phase.TERMINAL)
                replayed += len(indices)
                replay_batches += 1
                replay_seconds += perf_counter() - replay_start
            record(counts, batches, policies, occupied, active)
            total += int(active.sum())
            steps += active
            if np.any(active & (steps > 1000)):
                raise RuntimeError('Battle exceeded 1000 decisions')
            active &= ~terminal
            state, legal, tera = after, timestep.extras['legal_action_mask'], timestep.extras['tera_action_mask']
            draining |= steady_batches is None and getattr(options, 'games', None) is None and total >= options.target
            if not draining and next_id < game_end:
                open_lanes = np.flatnonzero(~active)
                fill_count = min(len(open_lanes), game_end - next_id)
                refill_start = perf_counter()
                if markers is not None:
                    marker.update(refill=refill_start, replacements=fill_count)
                for start in range(0, fill_count, chunk):
                    positions = open_lanes[start:min(start + chunk, fill_count)]
                    n = len(positions)
                    new_ids = np.arange(next_id, next_id + n, dtype=np.int32)
                    padded_ids = np.pad(new_ids, (0, chunk - n))
                    padded_positions = np.pad(positions, (0, chunk - n))
                    if rolling_pool is not None:
                        new = rolling_pool.get(next_id, n)
                    elif pool is None:
                        new = initialize(gather_teams(bank, padded_ids), padded_ids, seed)
                    else:
                        indices = padded_ids - pool_start
                        new = gather_pool(pool, np.maximum(indices, 0))
                    state, legal, tera = replace_lanes((state, legal, tera), new,
                        jnp.asarray(padded_positions), jnp.arange(chunk) < n)
                    ids[positions], steps[positions], active[positions] = new_ids, 0, True
                    policies[positions] = SCHEDULE_IDS[new_ids % len(SCHEDULE_IDS)]
                    next_id += n
                if fill_count:
                    if markers is not None:
                        marker.update(refill_submitted=perf_counter())
                    if not defer_refill:
                        with scope("ninjax.host_refill_wait"):
                            jax.block_until_ready((state, legal, tera))
                    refill_seconds += perf_counter() - refill_start
            if markers is not None:
                marker.update(end=perf_counter())
                markers.append(marker)
            if profile:
                diagnostics[-1]['refill_seconds'] = refill_seconds - diagnostics[-1].pop('refill_before')
            if batch_seconds is not None:
                batch_seconds.append(perf_counter() - select_started - (excluded_seconds - excluded_before))
            iteration += 1
            if steady_batches is not None and iteration >= steady_batches:
                break
            if iteration % 100 == 0:
                print(f'iteration={iteration} accepted={total} active={active.sum()} started={next_id}', flush=True)
    except BaseException:
        if barrier is not None:
            barrier.abort()
        if rolling_pool is not None:
            rolling_pool.close()
        raise
    if defer_refill:
        # Include outstanding replacements at the end of bounded steady windows.
        jax.block_until_ready((state, legal, tera))
    timed_end = perf_counter()
    if rolling_pool is not None:
        rolling_pool.close()
        timed_end = perf_counter()
    if barrier is not None:
        wait_started = perf_counter()
        barrier.wait()
        elapsed = perf_counter() - wait_started
        overhead['end_barrier'] += elapsed
        excluded_seconds += elapsed
    save_started = perf_counter()
    if markers is not None:
        (options.output / "host-markers.json").write_text(json.dumps(markers))

    if diagnostics:
        (options.output / 'batch-diagnostics.json').write_text(json.dumps(diagnostics, indent=2) + '\n')
    if batch_seconds is not None:
        np.save(options.output / 'batch-seconds.npy', batch_seconds)
    for index, rows in enumerate(trace):
        if len(rows) < width:
            trace[index] = np.pad(rows, ((0, width - len(rows)), (0, 0)))
    np.savez_compressed(options.output / 'refill-trace.npz', ids=trace_ids, steps=trace_steps, trace=trace)
    overhead['trace_serialization'] = perf_counter() - save_started
    excluded_seconds += overhead['trace_serialization']
    report_started = perf_counter()
    complete = (iteration >= steady_batches if steady_batches is not None else
                total >= options.target or getattr(options, 'games', None) is not None)
    report = dict(mode='refill', capacity=CAPACITY, packed=True, cache=bool(jax.config.jax_enable_compilation_cache),
                  device=jax.devices()[0].device_kind, jax_version=jax.__version__, seed=seed, width=width, target=options.target,
                  complete=complete, games=next_id-game_start, game_start=game_start, elapsed_seconds=perf_counter()-started,
                  refill_seconds=refill_seconds, replay_seconds=replay_seconds,
                  replayed=replayed, replay_batches=replay_batches, parity_leaves=parity,
                  steady_batches=steady_batches,
                  pool_seconds=pool_seconds, tail_batches=tail_batches, lane_slots=lane_slots,
                  pooled=summarize(sum(counts.values(), Counter())),
                  policies={name: summarize(c) for name, c in counts.items()})
    report['defer_refill'] = defer_refill
    report['timed_start'] = timed_start
    report['timed_end'] = timed_end
    report['selection_dispatch_seconds'] = selection_seconds if collect_timing else None
    report['readback_wait_seconds'] = readback_seconds if collect_timing else None
    report['async_pool'] = rolling_pool.statistics() if rolling_pool is not None else None
    report['active_fraction'] = total / lane_slots
    if batch_seconds is not None:
        report['median_batch_ms'] = float(np.median(batch_seconds) * 1000)
        report['p95_batch_ms'] = float(np.percentile(batch_seconds, 95) * 1000)
    report['timed_seconds'] = max(perf_counter() - started - excluded_seconds, 1e-9)
    report['accepted_decisions_per_second'] = total / report['timed_seconds']
    report['decisions_per_second_including_pool'] = total / (report['timed_seconds'] + pool_seconds)
    np.savetxt(options.output / 'batches.csv', batches, fmt='%d', delimiter=',',
               header='active,' + ','.join(f'above_{c}' for c in CAPS), comments='')
    overhead['report_preparation'] = perf_counter() - report_started
    report['overhead_seconds'] = overhead
    (options.output / 'summary.json').write_text(json.dumps(report, indent=2) + '\n')
    if not complete:
        raise RuntimeError(f'Team suite exhausted after {total} accepted decisions')
