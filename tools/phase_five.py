"""Run independent Phase 5 experiments on the Phase 4 team bank."""
import argparse
import csv
import json
from pathlib import Path
import sys

import numpy as np

from tools import benchmark_cuda_batch as batch
from tools.phase_four import GAMES, compare, trajectory_table


WINDOW = 160
TIMEOUT_SECONDS = 5400


def plan(options):
    """Build matched timing cases and a separate diagnostic capture."""
    specs = [
        ('control', 24576, []),
        *((f'steady-{width}', width, ['--steady-batches', str(WINDOW)])
          for width in (16384, 20480, 24576, 28672)),
        ('pool', 24576, ['--preinitialize']),
        ('narrow-tail', 24576, ['--tail-width', '8192']),
        ('profile', 24576, []),
    ]
    cases = []
    for label, width, extra in specs:
        case = batch.make_case(options, (label, width, 'on', options.memory_fraction))
        dest = options.output / label
        case.update(label=label, report=str(dest / 'summary.json'),
                    log=str(options.output / f'{label}.log'),
                    diagnostic=label == 'profile',
                    command=[sys.executable, '-u', '-m', 'tools.event_rollout', str(options.bank),
                             str(dest), '--mode', 'refill', '--width', str(width),
                             '--games', str(GAMES), *extra])
        case['environment'].update(NINJAX_BENCH_PACKED_EVENTS='1', NINJAX_BENCH_EVENT_CAPACITY='32',
                                   NINJAX_REALISTIC_PROFILE_DIR='', NINJAX_REALISTIC_PROFILE_STEPS='')
        if case['diagnostic']:
            case['environment'].update(NINJAX_REALISTIC_PROFILE_DIR=str(dest / 'traces'),
                                       NINJAX_REALISTIC_PROFILE_STEPS='80,250')
        cases.append(case)
    return cases


def validate_prefix(path, reference):
    """Compare every recorded steady-state decision with its reference game and step."""
    with np.load(path) as data:
        trace = data['trace']
        calls, lanes = np.nonzero(trace[:, :, 0])
        ids, steps = data['ids'][calls, lanes], data['steps'][calls, lanes]
        if np.any((ids < 0) | (ids >= reference.shape[0]) |
                  (steps < 0) | (steps >= reference.shape[1])):
            raise ValueError('Invalid reference coordinate')
        packed = np.ones(len(ids), dtype=np.uint64)
        for column in (1, 3, 4, 5, 6):
            packed = (packed << 8) | trace[calls, lanes, column]
        if not np.array_equal(reference[ids, steps], packed):
            raise ValueError('Steady-state trajectory differs from reference')
    return len(ids)


def evaluate(case, row, reference):
    """Validate trajectory parity before accepting timings."""
    path = Path(case['report'])
    if row['exit_status'] != '0' or not path.is_file():
        raise ValueError('Child process failed or omitted its summary')
    report = json.loads(path.read_text())
    if not report['complete'] or report['parity_leaves'] != 401:
        raise ValueError('Rollout incomplete or public step parity failed')
    if case['label'].startswith('steady-'):
        decisions = validate_prefix(path.parent / 'refill-trace.npz', reference)
        if report['active_fraction'] != 1 or decisions != case['width'] * WINDOW:
            raise ValueError('Steady-state window was not fully occupied')
    else:
        actual = trajectory_table(path.parent, GAMES)
        if compare(reference, actual) != (0, 0):
            raise ValueError('Complete trajectory differs from reference')
        decisions = int(np.count_nonzero(actual))
    if decisions != report['pooled']['decisions']:
        raise ValueError('Summary decision count differs from trace')
    if case['label'] == 'narrow-tail' and not report['tail_batches']:
        raise ValueError('Narrow runner was never used')
    if case['diagnostic']:
        if not (path.parent / 'batch-diagnostics.json').is_file():
            raise ValueError('Missing diagnostic batch timings')
        for index in (80, 250):
            capture = path.parent / 'traces' / f'batch-{index:05d}'
            if not (capture / 'queue-audit.json').is_file() or not list(capture.rglob('perfetto_trace.json.gz')):
                raise ValueError(f'Missing GPU capture for invocation {index}')
    row.update(phase='complete', decisions=decisions, active_fraction=report['active_fraction'],
               refill_seconds=report['refill_seconds'], replayed=report['replayed'],
               pool_seconds=report['pool_seconds'], tail_batches=report['tail_batches'],
               decisions_per_second_including_pool=(None if case['diagnostic'] else
                                                        report['decisions_per_second_including_pool']),
               accepted_decisions_per_second=(None if case['diagnostic'] else
                                               report['accepted_decisions_per_second']))


def main():
    """Print commands by default or run selected cases serially."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', required=True, type=Path)
    parser.add_argument('--bank', type=Path, default=Path('/workspace/bank'))
    parser.add_argument('--reference', type=Path, default=Path('/workspace/reference'))
    parser.add_argument('--case', action='append', help='Select cases by label. Repeat to select several.')
    parser.add_argument('--execute', action='store_true')
    parser.set_defaults(backend='gpu', memory_fraction=.90, rss_limit_mib=0)
    options = parser.parse_args()
    cases = plan(options)
    if options.case:
        if unknown := set(options.case) - {case['label'] for case in cases}:
            parser.error(f'Unknown cases {sorted(unknown)}')
        cases = [case for case in cases if case['label'] in options.case]
    manifest = dict(cases=cases, games=GAMES, timeout_seconds=TIMEOUT_SECONDS,
                    persistent_cache_enabled=False)
    if not options.execute:
        print(json.dumps(manifest, indent=2))
        return 0
    if (options.reference / 'bank.json').read_bytes() != (options.bank / 'manifest.json').read_bytes():
        parser.error('Team bank differs from reference')
    reference = trajectory_table(options.reference, GAMES)
    options.output.mkdir(parents=True, exist_ok=False)
    (options.output / 'manifest.json').write_text(json.dumps(manifest, indent=2))
    failed = False
    with (options.output / 'comparison.csv').open('w', newline='') as stream:
        for index, case in enumerate(cases):
            row = batch.run_case(case, TIMEOUT_SECONDS)
            row.update(decisions=None, active_fraction=None, refill_seconds=None, replayed=None,
                       pool_seconds=None, tail_batches=None, decisions_per_second_including_pool=None, error=None)
            try:
                evaluate(case, row, reference)
            except (OSError, ValueError, KeyError) as exc:
                row.update(phase='failed', error=str(exc))
                failed = True
            if index == 0:
                writer = csv.DictWriter(stream, fieldnames=list(row))
                writer.writeheader()
            writer.writerow(row)
            stream.flush()
            print(json.dumps(row), flush=True)
    return int(failed)


if __name__ == '__main__':
    sys.exit(main())
