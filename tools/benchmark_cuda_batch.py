"""Plan or serially execute the next CUDA staged-step experiment batch."""
import argparse
import csv
import gzip
import json
import os
from pathlib import Path
import platform
import re
import shutil
import subprocess
import sys
from time import perf_counter


def arguments():
    """Parse resource limits and select a dry run or execution."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    phase = parser.add_mutually_exclusive_group()
    phase.add_argument('--phase-one', action='store_true', help='Run the optimized throughput investigations')
    phase.add_argument('--phase-two', action='store_true', help='Isolate optimizations at the phase one peak')
    phase.add_argument('--phase-three-a', action='store_true', help='Measure event storage and grouped appends')
    phase.add_argument('--phase-three-b', action='store_true', help='Compare event layouts across capacities')
    parser.add_argument('--execute', action='store_true')
    parser.add_argument('--timeout', type=int, default=1800)
    parser.add_argument('--rss-limit-mib', type=int, default=0)
    parser.add_argument('--backend', choices=('gpu', 'cpu'), default='gpu')
    parser.add_argument('--memory-fraction', type=float, default=0.90)
    options = parser.parse_args()
    if options.timeout < 1 or options.rss_limit_mib < 0 or not 0 < options.memory_fraction < 1:
        parser.error('timeout must be positive, RSS nonnegative, and memory fraction between 0 and 1')
    return options


def experiments(options):
    """Construct distinct paired, boundary, and command-buffer experiments."""
    cases = []
    for width in (2048, 4096, 8192):
        for schedule in ('baseline', 'optimized'):
            cases.append((schedule, width, 'on', None))
        if width in (4096, 8192):
            cases.append(('queue-only', width, 'on', None))
    for width in (10240, 12288, 14336, 16384):
        cases.append(('optimized', width, 'on', None))
    for width in (8192, 16384):
        cases.append(('optimized', width, 'off', None))
    cases.append(('optimized', 16384, 'on', options.memory_fraction))
    return cases


def make_case(options, case):
    """Build one fresh-process command and its explicit environment changes."""
    schedule, width, buffers, fraction = case
    label = f'{schedule}-{width}-buffers-{buffers}'
    if fraction is not None:
        label += f'-memory-{fraction:g}'
    report = options.output / f'{label}.json'
    module = 'tools.benchmark_staged_step' if schedule == 'baseline' else 'tools.benchmark_optimized_step'
    command = [sys.executable, '-m', module, '--backend', options.backend, '--target', 'step',
               '--mapping', 'vmap', '--batch-size', str(width), '--workload', 'mixed',
               '--inflight', '1', '--latency-samples', '21', '--seconds', '10',
               '--rss-limit-mib', str(options.rss_limit_mib), '--output', str(report)]
    if schedule == 'queue-only':
        command.append('--queue-only')
    environment = {'JAX_ENABLE_COMPILATION_CACHE': 'false',
                   'JAX_PLATFORMS': 'cuda,cpu' if options.backend == 'gpu' else 'cpu',
                   'XLA_PYTHON_CLIENT_PREALLOCATE': 'false',
                   'XLA_FLAGS': '' if buffers == 'on' else '--xla_gpu_enable_command_buffer='}
    if fraction is not None:
        environment['XLA_PYTHON_CLIENT_MEM_FRACTION'] = str(fraction)
    return {'label': label, 'schedule': schedule, 'width': width, 'buffers': buffers,
            'memory_fraction': fraction, 'command': command, 'environment': environment,
            'report': str(report), 'log': str(options.output / f'{label}.log')}


def phase_one(options):
    """Compare lifetimes, queue depth and capacity with shared single-call controls."""
    fraction = options.memory_fraction
    cases = []
    settings = [(16384, None, False, 1), (16384, None, True, 1),
                (16384, fraction, False, 1), (16384, fraction, True, 1)]
    for width in (4096, 8192, 2048):
        settings.extend([(width, fraction, True, 1), (width, fraction, True, 16384 // width)])
    settings.extend((width, fraction, True, 1) for width in range(17408, 21505, 1024))
    for width, budget, release, depth in settings:
        schedule = 'release' if release else 'retained'
        case = make_case(options, (schedule, width, 'on', budget))
        label = case['label'] + f'-inflight-{depth}'
        report = options.output / f'{label}.json'
        case.update(label=label, inflight=depth, report=str(report), log=str(report.with_suffix('.log')))
        command = case['command']
        command[command.index('--output') + 1] = str(report)
        command[command.index('--inflight') + 1] = str(depth)
        command.extend(['--timing-repeats', '3'])
        if release:
            command.append('--release-buffers')
        if release and budget and width in (4096, 8192, 16384):
            command.extend(['--profile-dir', str(options.output / 'traces' / label),
                            '--profile-invocations', '2'])
        cases.append(case)
    return cases


def phase_two(options):
    """Bracket independent changes with controls before probing the width limit."""
    settings = [(name, 20480) for name in
                ('control', 'scalar-stats', 'hybrid', 'donate', 'fusion', 'repeat')]
    settings.extend(('control', width) for width in (22528, 23552, 24576))
    cases = []
    for name, width in settings:
        case = make_case(options, (name, width, 'on', options.memory_fraction))
        command = case['command']
        command.extend(['--release-buffers', '--timing-repeats', '3',
                        '--experiment', 'control' if name == 'repeat' else name])
        if width == 20480 and name != 'repeat':
            command.extend(['--profile-dir', str(options.output / 'traces' / case['label']),
                            '--profile-invocations', '2'])
        cases.append(case)
    return cases


def phase_three_a(options):
    """Reuse one full oracle and time each distinct event configuration once."""
    reference = str(options.output / 'control-reference.pickle')
    cases = []
    for name, capacity in (('control', 128), ('fusion-donate', 128),
                           ('events-64', 64), ('events-32', 32), ('events-16', 16),
                           ('events-off', 0), ('grouped', 128)):
        case = make_case(options, (name, 20480, 'on', options.memory_fraction))
        case['environment']['NINJAX_BENCH_EVENT_CAPACITY'] = str(capacity)
        case['diagnostic'] = capacity != 128
        case['command'].extend([
            '--experiment', 'control' if case['diagnostic'] else name,
            '--release-buffers', '--timing-repeats', '1',
            '--profile-dir', str(options.output / 'traces' / case['label']),
            '--profile-invocations', '1',
            '--save-reference' if name == 'control' else '--load-reference', reference])
        cases.append(case)
    return cases


def phase_three_b(options):
    """Pair layouts at each capacity, then probe fusion and wider batches."""
    reference = str(options.output / 'control-reference.pickle')
    settings = [('control', 20480, 128), ('packed', 20480, 128)]
    for capacity in (64, 48, 40, 32, 16):
        settings.extend([(f'events-{capacity}', 20480, capacity),
                         (f'packed-{capacity}', 20480, capacity)])
    settings.extend([('fusion-donate', 20480, 128), ('packed-fusion-donate', 20480, 128),
                     ('packed', 24576, 128), ('packed', 28672, 128)])
    cases = []
    for name, width, capacity in settings:
        case = make_case(options, (name, width, 'on', options.memory_fraction))
        packed = name.startswith('packed')
        case.update(packed=packed, diagnostic=capacity != 128, capacity=capacity)
        case['environment'].update(NINJAX_BENCH_EVENT_CAPACITY=str(capacity),
                                   NINJAX_BENCH_PACKED_EVENTS='1' if packed else '0')
        case['command'].extend([
            '--experiment', 'fusion-donate' if name.endswith('fusion-donate') else 'control',
            '--release-buffers', '--timing-repeats', '1',
            '--profile-dir', str(options.output / 'traces' / case['label']),
            '--profile-invocations', '1',
            '--save-reference' if name == 'control' else '--load-reference', reference])
        cases.append(case)
    return cases


def copy_metrics(directory, width, capacity, columns=11):
    """Measure GPU copy payloads per trace window. Size matches are proxies."""
    trace, = directory.rglob('perfetto_trace.json.gz')
    with gzip.open(trace, 'rt') as stream:
        events = json.load(stream)['traceEvents']
    devices = {e['pid'] for e in events if e.get('name') == 'process_name'
               and e['args']['name'].startswith('/device:GPU:')}
    windows = [(e['ts'], e['ts'] + e['dur']) for e in events
               if e.get('name') == 'ninjax.warmed_invocation']
    if not devices or not windows:
        raise ValueError('Missing GPU or warmed trace window')
    payload = matches = duration = 0
    for event in events:
        if event.get('pid') not in devices or event.get('name') != 'MemcpyD2D':
            continue
        if not any(start <= event['ts'] < end for start, end in windows):
            continue
        size = int(re.search(r'size:(\d+)', event['args']['memcpy_details'])[1])
        payload += size
        if size == width * capacity * columns * 4:
            matches += 1
            duration += event['dur']
    return {'d2d_bytes': payload / len(windows), 'event_size_copies': matches / len(windows),
            'event_size_copy_ms': duration / (1000 * len(windows))}


def run_case(case, timeout):
    """Run one process and retain its partial report and exit status."""
    environment = os.environ.copy()
    for key in ('NINJAX_BENCH_PACKED_EVENTS', 'NINJAX_BENCH_EVENT_CAPACITY',
                'XLA_FLAGS', 'JAX_COMPILATION_CACHE_DIR', 'XLA_CLIENT_MEM_FRACTION',
                'XLA_PYTHON_CLIENT_MEM_FRACTION', 'TF_GPU_ALLOCATOR'):
        environment.pop(key, None)
    environment.update(case['environment'])
    start = perf_counter()
    with Path(case['log']).open('w') as log:
        try:
            result = subprocess.run(case['command'], env=environment, stdout=log,
                                    stderr=subprocess.STDOUT, timeout=timeout, check=False)
            status = str(result.returncode)
        except subprocess.TimeoutExpired:
            status = 'timeout'
    report_path = Path(case['report'])
    report = json.loads(report_path.read_text()) if report_path.exists() else {}
    throughput = report.get('throughput', {})
    latency = report.get('synchronized_latency_ms', {})
    events = report.get('event_diagnostics', {})
    copies = {}
    if 'diagnostic' in case and report.get('profile_dir') and report.get('backend') == 'gpu':
        try:
            copies = copy_metrics(Path(report['profile_dir']), case['width'], events['capacity'],
                                  events['storage_columns'])
        except (OSError, EOFError, ValueError, KeyError, TypeError) as exc:
            copies['trace_error'] = str(exc)
    return {'label': case['label'], 'schedule': case['schedule'], 'width': case['width'],
            'storage_columns': events.get('storage_columns'), 'capacity': events.get('capacity'),
            'd2d_bytes': copies.get('d2d_bytes'), 'event_size_copies': copies.get('event_size_copies'),
            'event_size_copy_ms': copies.get('event_size_copy_ms'), 'trace_error': copies.get('trace_error'),
            'diagnostic': case.get('diagnostic', False),
            'max_event_count': events.get('max_count'), 'overflow_lanes': events.get('overflow_lanes'),
            'full_event_parity': events.get('full_event_parity'),
            'buffers': case['buffers'], 'memory_fraction': case['memory_fraction'],
            'inflight': case.get('inflight', 1),
            'peak_device_bytes': (report.get('allocator_after_timing') or {}).get('peak_bytes_in_use'),
            'exit_status': status, 'phase': report.get('phase'), 'wall_seconds': perf_counter() - start,
            'accepted_decisions_per_second': throughput.get('work_units_per_second'),
            'accepted_per_invocation': throughput.get('active_units_per_invocation'),
            'p50_ms': latency.get('p50'), 'p95_ms': latency.get('p95'),
            'peak_rss_mib': report.get('peak_rss_mib'), 'parity_leaves': report.get('parity_leaves')}


def main():
    """Save a reproducible plan and execute its cases sequentially when requested."""
    options = arguments()
    if options.phase_three_b:
        cases = phase_three_b(options)
    elif options.phase_three_a:
        cases = phase_three_a(options)
    elif options.phase_two:
        cases = phase_two(options)
    elif options.phase_one:
        cases = phase_one(options)
    else:
        cases = [make_case(options, case) for case in experiments(options)]
    manifest = {'cases': cases, 'timeout_seconds': options.timeout, 'python': sys.version,
                'platform': platform.platform(), 'persistent_cache_enabled': False}
    if not options.execute:
        print(json.dumps(manifest, indent=2))
        return 0
    if options.backend == 'gpu' and (smi := shutil.which('nvidia-smi')):
        hardware = subprocess.run(
            [smi, '--query-gpu=name,uuid,pci.bus_id,driver_version,memory.total', '--format=csv'],
            capture_output=True, text=True, timeout=15, check=False)
        manifest['nvidia_smi'] = hardware.stdout or hardware.stderr
    options.output.mkdir(parents=True, exist_ok=False)
    (options.output / 'manifest.json').write_text(json.dumps(manifest, indent=2) + '\n')
    failed = False
    with (options.output / 'comparison.csv').open('w', newline='') as output:
        writer = None
        for case in cases:
            row = run_case(case, options.timeout)
            if writer is None:
                writer = csv.DictWriter(output, fieldnames=list(row))
                writer.writeheader()
            writer.writerow(row)
            output.flush()
            print(json.dumps(row), flush=True)
            failed |= row['exit_status'] != '0' or row['phase'] != 'complete'
            if (options.phase_three_a or options.phase_three_b) and case['schedule'] == 'control' and failed:
                # Every remaining case needs a trusted, complete control.
                break
    return int(failed)


if __name__ == '__main__':
    sys.exit(main())
