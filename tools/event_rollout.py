"""Collect packed Gen 9 event occupancy across complete GPU battle cohorts."""
import argparse
from collections import Counter
import json
import os
from pathlib import Path
from time import perf_counter

import jax
import numpy as np

from ninjax.battle.types import Phase
from ninjax.records.events import CAPACITY, PACKED_EVENTS, RECORD_EVENTS
from tools.event_rollout_common import CAPS, SCHEDULE_IDS, check_first, initialize, record, select
from tools.event_refill import collect_refill
from tools.event_recovery import recover
from tools.event_staged_runner import compile_runner
from tools.event_study import POLICIES, summarize
from tools.event_team_bank import gather_teams, load_bank


def collect(options, bank, games, seed):
    """Drain each cohort to termination and stop after reaching the target."""
    counts = {name: Counter() for name in POLICIES}
    batches = []
    run = None
    started = perf_counter()
    total = 0
    excluded_seconds = 0.0
    replayed = replay_batches = 0
    replay_seconds = 0.0
    for start in range(0, games, options.width):
        ids = np.arange(start, start + options.width, dtype=np.int32)
        active = ids < games
        ids = np.where(active, ids, 0)
        policies = SCHEDULE_IDS[ids % len(SCHEDULE_IDS)]
        initial_reset_start = perf_counter()
        state, legal, tera = initialize(gather_teams(bank, ids), ids, seed)
        if start == 0:
            jax.block_until_ready((state, legal, tera))
            excluded_seconds += perf_counter() - initial_reset_start
        trace = []
        for step in range(1000):
            select_start = perf_counter()
            action = select(state, legal, tera, ids, policies, seed, step)
            if run is None:
                jax.block_until_ready(action)
                compile_started = select_start
                run = compile_runner(state, action, options.output / 'compile.json')
                # The staged compiler clears the reset and policy JIT caches.
                if getattr(options, 'games', None) is not None:
                    jax.block_until_ready(initialize(gather_teams(bank, ids), ids, seed))
                    jax.block_until_ready(select(state, legal, tera, ids, policies, seed, step))
                excluded_seconds += perf_counter() - compile_started
            after, timestep, accepted = run(state, action)
            events = after.battle.events
            occupied, overflow, terminal, valid, encoded, transformations = jax.device_get((
                events.count, events.overflow, after.phase == Phase.TERMINAL,
                accepted.astype(bool), action.encode(), action.transformation))
            trace.append(np.column_stack((active, occupied, overflow, encoded, transformations)).astype(np.uint8))
            if np.any(active & (~valid | (occupied > CAPACITY))) or (
                    CAPACITY not in (24, 32) and np.any(active & overflow)):
                np.savez_compressed(options.output / 'failure.npz', ids=ids, trace=trace, accepted=valid)
                raise RuntimeError(f'Rejected decision or overflow in cohort {start}, step {step}')
            if start == 0 and step == 0:
                parity_started = perf_counter()
                parity = check_first((state, action), (after, timestep, accepted))
                excluded_seconds += perf_counter() - parity_started
                print(f'Public step parity passed for {parity} leaves', flush=True)
            indices = np.flatnonzero(active & overflow)
            if indices.size:
                replay_start = perf_counter()
                try:
                    after, timestep, full_counts = recover(
                        state, action, after, timestep, indices,
                        options.output / f'replay-{start}-{step}.pickle')
                except Exception:
                    np.savez_compressed(options.output / 'failure.npz', ids=ids, trace=trace, accepted=valid)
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
            active &= ~terminal
            if not active.any():
                break
            state = after
            legal = timestep.extras['legal_action_mask']
            tera = timestep.extras['tera_action_mask']
            if step % 20 == 0:
                print(f'cohort={start} step={step} accepted={total}', flush=True)
        else:
            raise RuntimeError('Cohort exceeded 1000 decisions')
        save_started = perf_counter()
        np.savez_compressed(options.output / f'games-{start}.npz', ids=ids, policies=policies, trace=trace)
        excluded_seconds += perf_counter() - save_started
        pooled = sum(counts.values(), Counter())
        complete = (start + options.width >= games if getattr(options, 'games', None) is not None
                    else total >= options.target)
        report = dict(seed=seed, width=options.width, target=options.target, complete=complete,
                      games=min(start + options.width, games), elapsed_seconds=perf_counter() - started,
                      device=jax.devices()[0].device_kind, jax_version=jax.__version__,
                      packed=PACKED_EVENTS, capacity=CAPACITY, cache=bool(jax.config.jax_enable_compilation_cache),
                      parity_leaves=parity, pooled=summarize(pooled), replayed=replayed,
                      replay_batches=replay_batches, replay_seconds=replay_seconds,
                      policies={name: summarize(c) for name, c in counts.items()})
        report['accepted_decisions_per_second'] = total / max(perf_counter() - started - excluded_seconds, 1e-9)
        report['active_fraction'] = total / (len(batches) * options.width)
        np.savetxt(options.output / 'batches.csv', batches, fmt='%d', delimiter=',',
                   header='active,' + ','.join(f'above_{c}' for c in CAPS), comments='')
        (options.output / 'summary.json').write_text(json.dumps(report, indent=2) + '\n')
        if complete:
            return
    raise RuntimeError(f'Team suite exhausted after {total} accepted decisions')


def main():
    """Run the event study in a fresh directory with no persistent cache."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('bank', type=Path)
    parser.add_argument('output', type=Path)
    parser.add_argument('--width', type=int, default=16384)
    parser.add_argument('--target', type=int, default=10_000_000)
    parser.add_argument('--games', type=int, help='Run exactly this many games and drain them')
    parser.add_argument('--mode', choices=('fixed', 'refill'), default='fixed')
    parser.add_argument('--refill-chunk', type=int, default=256)
    parser.add_argument('--steady-batches', type=int)
    parser.add_argument('--preinitialize', action='store_true')
    parser.add_argument('--tail-width', type=int)
    args = parser.parse_args()
    if args.steady_batches is not None and (
            args.mode != 'refill' or args.steady_batches < 1 or args.games is None):
        parser.error('--steady-batches requires refill mode, --games and a positive count')
    if args.preinitialize and (args.mode != 'refill' or args.games is None):
        parser.error('--preinitialize requires refill mode and --games')
    if args.tail_width is not None and (
            args.mode != 'refill' or not 0 < args.tail_width < args.width or args.steady_batches):
        parser.error('--tail-width requires finite refill mode and a smaller positive width')
    if min(args.width, args.target, args.refill_chunk) < 1 or not (PACKED_EVENTS and RECORD_EVENTS and CAPACITY in (24, 32, 128)):
        parser.error('Require positive width and target with packed 24-, 32- or 128-slot recording')
    os.sched_setaffinity(0, sorted(os.sched_getaffinity(0))[:2])
    jax.config.update('jax_enable_compilation_cache', False)
    if jax.default_backend() != 'gpu':
        raise RuntimeError('GPU required')
    args.output.mkdir(parents=True, exist_ok=False)
    metadata_path = args.output / "bank.json"
    metadata_path.write_bytes((args.bank / "manifest.json").read_bytes())
    metadata = json.loads(metadata_path.read_text())
    if args.games is not None:
        if not 1 <= args.games <= metadata['games']:
            parser.error('--games must fit the team bank')
        metadata['games'] = args.games
    if args.mode == 'refill':
        collect_refill(args, load_bank(args.bank), metadata['games'], metadata['seed'])
    else:
        collect(args, load_bank(args.bank), metadata['games'], metadata['seed'])


if __name__ == '__main__':
    main()
