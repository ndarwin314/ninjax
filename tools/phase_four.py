"""Plan and run matched packed-32 rollout, replay and profiling experiments."""
import argparse
import csv
import json
from pathlib import Path
import sys

import numpy as np

from tools import benchmark_cuda_batch as batch


GAMES = 98_304
WIDTHS = (16384, 20480, 24576, 28672, 32768)
VARIANTS = ('control', 'routing-split', 'routing-unfused', 'donate', 'routing-split-donate')


def plan(options):
    """Use one process per case, with matched games and one warmed timing window."""
    cases = []
    for mode, width in [('fixed', WIDTHS[0]), *(('refill', w) for w in WIDTHS)]:
        case = batch.make_case(options, (mode, width, 'on', options.memory_fraction))
        dest = options.output / case['label']
        case.update(kind='rollout', report=str(dest / 'summary.json'),
                    command=[sys.executable, '-u', '-m', 'tools.event_rollout', str(options.bank),
                             str(dest), '--mode', mode, '--width', str(width), '--games', str(GAMES)])
        cases.append(case)
    case = batch.make_case(options, ('recovery', WIDTHS[0], 'on', options.memory_fraction))
    dest = options.output / 'recovery'
    case.update(kind='recovery', report=str(dest / 'report.json'),
                command=[sys.executable, '-u', '-m', 'tools.benchmark_event_recovery',
                         '--output', str(dest), '--width', str(WIDTHS[0]), '--counts', '0', '1', '4'])
    cases.append(case)
    for variant in VARIANTS:
        case = batch.make_case(options, (variant, 20480, 'on', options.memory_fraction))
        case.update(kind='profile', diagnostic=True)
        case['command'].extend(['--experiment', variant, '--release-buffers', '--timing-repeats', '1',
                                '--load-reference', str(options.reference / 'control-reference.pickle'),
                                '--profile-dir', str(options.output / 'traces' / case['label']),
                                '--profile-invocations', '1'])
        cases.append(case)
    for case in cases:
        case['environment'].update(NINJAX_BENCH_PACKED_EVENTS='1', NINJAX_BENCH_EVENT_CAPACITY='32')
    return cases


def trajectory_table(directory, games):
    """Align active rows by game and decision, independent of the GPU lane."""
    files = sorted(directory.glob('games-*.npz'))
    if (directory / 'refill-trace.npz').exists():
        files = [directory / 'refill-trace.npz']
    # Bit 40 distinguishes a valid all-zero row from a missing decision.
    table = np.zeros((games, 128), np.uint64)
    for path in files:
        with np.load(path) as data:
            trace = data['trace']
            steps, lanes = np.nonzero(trace[:, :, 0])
            ids = data['ids']
            if ids.ndim == 1:
                ids = ids[lanes]
            else:
                ids = ids[steps, lanes]
            rows = trace[steps, lanes]
            if 'steps' in data:
                steps = data['steps'][steps, lanes]
            if ids.min() < 0 or ids.max() >= games or steps.min() < 0 or steps.max() >= 1000:
                raise ValueError(f'Invalid game or step in {path}')
            if steps.max() >= table.shape[1]:
                table = np.pad(table, ((0, 0), (0, int(steps.max()) + 1 - table.shape[1])))
            packed = np.ones(len(ids), np.uint64)
            # Retain full count, both choices and Tera. Recovery changes the overflow bit.
            for column in (1, 3, 4, 5, 6):
                packed = (packed << 8) | rows[:, column]
            if np.any(table[ids, steps]):
                raise ValueError(f'Duplicate game rows across files in {path}')
            table[ids, steps] = packed
            if np.count_nonzero(table[ids, steps] != packed):
                raise ValueError(f'Conflicting game rows in {path}')
    if not np.all(table[:, 0]):
        raise ValueError('Missing games')
    return table


def compare(reference, actual):
    """Report mismatches including changes in game length."""
    width = max(reference.shape[1], actual.shape[1])
    left = np.pad(reference, ((0, 0), (0, width - reference.shape[1])))
    right = np.pad(actual, ((0, 0), (0, width - actual.shape[1])))
    mismatch = left != right
    return int(mismatch.any(axis=1).sum()), int(mismatch.sum())


def evaluate(case, row, reference):
    """Require successful completion and check saved trajectory agreement."""
    path = Path(case['report'])
    row.update(kind=case['kind'], active_fraction=None, decisions=None, replayed=None,
               mismatch_games=None, mismatch_decisions=None, error=None)
    if row['exit_status'] != '0' or not path.exists():
        raise ValueError('Child failed or report missing, see case log')
    report = json.loads(path.read_text())
    if case['kind'] == 'rollout':
        actual = trajectory_table(path.parent, GAMES)
        games, decisions = compare(reference, actual)
        row.update(accepted_decisions_per_second=report['accepted_decisions_per_second'],
                   active_fraction=report['active_fraction'], decisions=report['pooled']['decisions'],
                   replayed=report['replayed'], mismatch_games=games, mismatch_decisions=decisions)
        if (not report['complete'] or report['games'] != GAMES or report['parity_leaves'] != 401
                or row['decisions'] != np.count_nonzero(actual) or games):
            raise ValueError('Rollout completion or trajectory check failed')
    elif case['kind'] == 'recovery':
        if [entry['affected'] for entry in report['records']] != [0, 1, 4]:
            raise ValueError('Incomplete recovery results')
    elif (row['phase'] != 'complete' or row['parity_leaves'] != 401 or row['overflow_lanes'] != 0
          or row['storage_columns'] != 6 or row['capacity'] != 32 or row['d2d_bytes'] is None):
        raise ValueError('Incomplete profiling or parity check')
    row['phase'] = 'complete'


def main():
    """Print the dry-run manifest or execute serially, preserving each result."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', required=True, type=Path)
    parser.add_argument('--bank', type=Path, default=Path('/workspace/bank'))
    parser.add_argument('--reference', type=Path, default=Path('/workspace/reference'))
    parser.add_argument('--execute', action='store_true')
    parser.set_defaults(backend='gpu', memory_fraction=.90, rss_limit_mib=0)
    options = parser.parse_args()
    cases = plan(options)
    manifest = dict(cases=cases, games=GAMES, timeout_seconds=5400, persistent_cache_enabled=False)
    if not options.execute:
        print(json.dumps(manifest, indent=2))
        return 0
    if not (options.reference / 'control-reference.pickle').is_file():
        parser.error('Missing trusted Phase 3B reference')
    if (options.reference / 'bank.json').read_bytes() != (options.bank / 'manifest.json').read_bytes():
        parser.error('Team bank differs from reference')
    reference = trajectory_table(options.reference, GAMES)
    options.output.mkdir(parents=True, exist_ok=False)
    (options.output / 'manifest.json').write_text(json.dumps(manifest, indent=2))
    failed = False
    with (options.output / 'comparison.csv').open('w', newline='') as stream:
        for index, case in enumerate(cases):
            row = batch.run_case(case, manifest['timeout_seconds'])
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
            if index == 0 and failed:
                break
    return int(failed)


if __name__ == '__main__':
    sys.exit(main())
