"""Compare execution benchmark JSON reports and optionally summarize Perfetto traces."""
import argparse
from collections import Counter
import gzip
import json
from pathlib import Path
import re


_MIB = 1024 ** 2
_GPU_TRACK = re.compile(r'\b(?:GPU|ROCM|CUDA)(?:\b|:)', re.IGNORECASE)
_DEVICE_COPY = re.compile(r'memcpy|memset|memory copy|memory set', re.IGNORECASE)
_LAUNCH_DIMENSIONS = re.compile(r'\bgrid:\s*(\d+),(\d+),(\d+)\s+block:\s*(\d+),(\d+),(\d+)')
_INVOCATION_MARKER = 'ninjax.warmed_invocation'


def _read(path):
    """Decode an ordinary or gzip-compressed JSON file."""
    opener = gzip.open if path.suffix == '.gz' else open
    with opener(path, 'rt', encoding='utf-8') as stream:
        return json.load(stream)


def _mib(value):
    """Convert a reported byte count to MiB."""
    return None if value is None else value / _MIB


def benchmark_row(path):
    """Extract comparable metrics while retaining incomplete reports."""
    row = {'report': str(path), 'status': 'missing'}
    try:
        record = _read(path)
        if not isinstance(record, dict):
            raise ValueError('expected a benchmark JSON object')
    except FileNotFoundError:
        return row
    except (OSError, ValueError) as error:
        return {**row, 'status': 'unreadable', 'error': str(error)}

    config = record.get('configuration', {})
    throughput = record.get('throughput') or {}
    latency = record.get('synchronized_latency_ms') or {}
    telemetry = record.get('gpu_telemetry') or {}
    metrics = telemetry.get('metrics', {})
    busy = metrics.get('gpu_utilization_percent', {})
    memory = metrics.get('vram_used_bytes', {})
    branches = record.get('scalar_branch_summary') or {}
    partial_branches = not branches and bool(record.get('scalar_branch_samples'))
    if partial_branches:
        decisions = [sample['decisions'] for sample in record['scalar_branch_samples']]
        branches = dict(steps=len(decisions), min=min(decisions), mean=sum(decisions) / len(decisions),
                        max=max(decisions))
    return {
        **row,
        'status': record.get('phase', 'unknown'),
        'last_completed_phase': record.get('last_completed_phase'),
        'error': record.get('error'),
        'backend': record.get('backend'),
        'requested_backend': config.get('backend'),
        'device': record.get('device_kind', record.get('device')),
        'target': config.get('target'),
        'workload': config.get('workload'),
        'batch_scenarios': record.get('batch_scenarios'),
        'mapping': config.get('mapping'),
        'batch': config.get('batch_size'),
        'horizon': config.get('horizon'),
        'inflight': config.get('inflight'),
        'trace_seconds': record.get('trace_seconds'),
        'lower_seconds': record.get('lower_seconds'),
        'compile_seconds': record.get('backend_compile_seconds'),
        'latency_p50_ms': latency.get('p50'),
        'latency_p95_ms': latency.get('p95'),
        'work_units_per_second': throughput.get('work_units_per_second'),
        'work_unit': throughput.get('work_unit'),
        'telemetry_status': telemetry.get('reason'),
        'telemetry_samples': telemetry.get('sample_count'),
        'gpu_mean_percent': busy.get('mean'),
        'gpu_max_percent': busy.get('max'),
        'vram_mean_mib': _mib(memory.get('mean')),
        'vram_peak_mib': _mib(memory.get('max')),
        'peak_rss_mib': record.get('peak_rss_mib'),
        'stablehlo_ops': record.get('stablehlo_ops') or {},
        'scalar_branch_stats': {key: branches.get(key) for key in ('steps', 'min', 'mean', 'max')},
        'scalar_branch_stats_partial': partial_branches,
        'scalar_branch_top_locations': branches.get('top_locations', [])[:5],
    }


def _tracks(events):
    """Read the process and thread names attached to trace IDs."""
    processes = {}
    threads = {}
    for event in events:
        if event.get('ph') != 'M':
            continue
        name = event.get('args', {}).get('name', '')
        pid = event.get('pid')
        if event.get('name') == 'process_name':
            processes[pid] = name
        elif event.get('name') == 'thread_name':
            threads[pid, event.get('tid')] = name
    return processes, threads


def _activity_kind(event, process, thread):
    """Classify device stream activities separately from host calls."""
    name = event.get('name', '')
    args = event.get('args', {})
    if not _GPU_TRACK.search(process):
        return 'host' if process else 'unclassified'
    if _DEVICE_COPY.search(name) or 'memcpy_details' in args:
        return 'gpu_memory'
    if 'kernel_details' in args or 'stream' in thread.lower():
        return 'gpu_kernel'
    return 'gpu_other'


def _covered_time(intervals):
    """Return the union length of possibly overlapping intervals."""
    total = 0.
    last = float('-inf')
    for start, end in sorted(intervals):
        total += max(0., end - max(start, last))
        last = max(last, end)
    return total


def trace_summary(path, top=8):
    """Summarize complete trace events, restricting to warmed markers when present."""
    summary = {'trace': str(path), 'status': 'missing'}
    try:
        document = _read(path)
        events = document.get('traceEvents') if isinstance(document, dict) else document
        if not isinstance(events, list):
            raise ValueError('expected a Chrome or Perfetto JSON traceEvents array')
    except FileNotFoundError:
        return summary
    except (OSError, ValueError) as error:
        return {**summary, 'status': 'unreadable', 'error': str(error)}

    events = [event for event in events if isinstance(event, dict)]
    processes, threads = _tracks(events)
    complete = [event for event in events if event.get('ph') == 'X'
                and isinstance(event.get('ts'), (int, float))
                and isinstance(event.get('dur'), (int, float)) and event['dur'] > 0]
    markers = [(event['ts'], event['ts'] + event['dur']) for event in complete
               if event.get('name') == _INVOCATION_MARKER]
    counts = Counter()
    durations = Counter()
    launch_shapes = Counter()
    kernel_intervals = []
    for event in complete:
        if event.get('name') == _INVOCATION_MARKER:
            continue
        start, end = event['ts'], event['ts'] + event['dur']
        ranges = [(max(start, low), min(end, high)) for low, high in markers] if markers else [(start, end)]
        ranges = [(low, high) for low, high in ranges if low < high]
        if not ranges:
            continue
        pid = event.get('pid')
        kind = _activity_kind(event, processes.get(pid, ''), threads.get((pid, event.get('tid')), ''))
        key = kind, event.get('name', '<unnamed>')
        counts[key] += 1
        durations[key] += _covered_time(ranges) / 1000
        if kind == 'gpu_kernel':
            kernel_intervals.extend(ranges)
            shape = _LAUNCH_DIMENSIONS.search(str(event.get('args', {}).get('kernel_details', '')))
            if shape:
                gx, gy, gz, bx, by, bz = map(int, shape.groups())
                launch_shapes[gx * gy * gz, bx * by * bz] += 1

    activities = {}
    for kind in ('gpu_kernel', 'gpu_memory', 'gpu_other', 'host', 'unclassified'):
        matching = [(key, duration) for key, duration in durations.most_common() if key[0] == kind]
        if matching:
            activities[kind] = {
                'events': sum(counts[key] for key, _ in matching),
                'sum_duration_ms': sum(duration for _, duration in matching),
                'top': [dict(name=name, events=counts[bucket, name], sum_duration_ms=duration)
                        for (bucket, name), duration in matching[:top]],
            }
    shape_samples = sum(launch_shapes.values())
    single_block = sum(count for (blocks, _), count in launch_shapes.items() if blocks == 1)
    return {
        **summary,
        'status': 'complete',
        'scope': 'warmed invocation windows' if markers else 'entire trace',
        'marked_invocations': len(markers),
        'marked_wall_time_ms': _covered_time(markers) / 1000 if markers else None,
        'gpu_kernel_union_ms': _covered_time(kernel_intervals) / 1000 if kernel_intervals else None,
        'gpu_launch_dimensions': {
            'sample_count': shape_samples,
            'single_block_launches': single_block,
            'single_block_fraction': single_block / shape_samples if shape_samples else None,
            'top_shapes': [dict(blocks=blocks, threads_per_block=threads, launches=count)
                           for (blocks, threads), count in launch_shapes.most_common(top)],
        },
        'activities': activities,
    }


def _cell(value):
    """Format a compact Markdown value, keeping unavailable metrics distinct."""
    if value is None:
        return '—'
    if isinstance(value, float):
        return f'{value:,.3f}'
    return str(value).replace('|', r'\|').replace('\n', ' ')


def _table(headers, rows):
    """Render one Markdown table."""
    lines = ['| ' + ' | '.join(headers) + ' |', '| ' + ' | '.join(['---'] * len(headers)) + ' |']
    lines.extend('| ' + ' | '.join(_cell(value) for value in row) + ' |' for row in rows)
    return lines


def _pair(first, second):
    """Display two related values in one cell, preserving missing sides."""
    return None if first is None and second is None else f'{_cell(first)} / {_cell(second)}'


def _comparison(rows):
    """Render aligned timing and branch tables for the available benchmarks."""
    display = []
    control = []
    notes = []
    for row in rows:
        label = Path(row['report']).stem
        status = row['status']
        if row.get('last_completed_phase'):
            status += f" after {row['last_completed_phase']}"
        backend = row.get('backend') or (f"{row['requested_backend']} requested" if row.get('requested_backend') else None)
        display.append((label, backend, row.get('target'), row.get('workload'), row.get('mapping'),
                        row.get('batch'), row.get('horizon'), row.get('inflight'), status, row.get('compile_seconds'),
                        _pair(row.get('latency_p50_ms'), row.get('latency_p95_ms')),
                        row.get('work_units_per_second'), row.get('work_unit'),
                        _pair(row.get('gpu_mean_percent'), row.get('gpu_max_percent')),
                        _pair(row.get('vram_mean_mib'), row.get('vram_peak_mib')), row.get('peak_rss_mib')))
        ops = row.get('stablehlo_ops', {})
        branches = row.get('scalar_branch_stats', {})
        samples = branches.get('steps')
        if row.get('scalar_branch_stats_partial'):
            samples = f'{samples} (partial)'
        control.append((label, ops.get('case'), ops.get('while'), ops.get('select'), samples,
                        branches.get('min'), branches.get('mean'), branches.get('max')))
        if row.get('error'):
            notes.append(f"- **{_cell(label)}** {_cell(row['error'])}")
        elif row.get('telemetry_status'):
            notes.append(f"- **{_cell(label)}** {_cell(row['telemetry_status'])}")
    execution_columns = (
        'Report', 'Backend', 'Target', 'Workload', 'Mapping', 'Batch', 'Horizon', 'Inflight', 'Phase',
        'Compile s', 'p50 / p95 ms', 'Units/s', 'Unit', 'GPU avg / max %', 'VRAM avg / peak MiB', 'RSS MiB',
    )
    control_columns = (
        'Report', 'StableHLO case', 'StableHLO while', 'StableHLO select', 'Scalar samples',
        'Min decisions', 'Mean decisions', 'Max decisions',
    )
    lines = ['## Execution', '', *_table(execution_columns, display), '',
             '## Branching', '', *_table(control_columns, control)]
    if notes:
        lines.extend(('', *notes))
    return lines


def _traces(summaries):
    """Render named trace activities without merging host and device durations."""
    lines = ['## Runtime traces']
    for summary in summaries:
        lines.extend(('', f"### {_cell(Path(summary['trace']).name)}", ''))
        if summary['status'] != 'complete':
            lines.append(_cell(summary.get('error', summary['status'])))
            continue
        lines.append(f"Scope is {summary['scope']}. Durations can overlap.")
        if summary['gpu_kernel_union_ms'] is None:
            lines.append('No classified GPU kernel spans were present.')
        else:
            lines.append(f"The union of GPU kernel spans covers {_cell(summary['gpu_kernel_union_ms'])} ms.")
        dimensions = summary['gpu_launch_dimensions']
        if dimensions['sample_count']:
            lines.append(f"{dimensions['single_block_launches']:,} of {dimensions['sample_count']:,} "
                         'kernels with launch dimensions used a single block.')
        events = [(kind, top['name'], top['events'], top['sum_duration_ms'])
                  for kind, activity in summary['activities'].items() for top in activity['top']]
        lines.extend(('', *_table(('Activity', 'Name', 'Events', 'Summed ms'), events)))
    return lines


def main(argv=None):
    """Read one or more benchmark or trace artifacts and print a comparison."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('reports', type=Path, nargs='*', help='Execution benchmark JSON files')
    parser.add_argument('--trace', type=Path, action='append', default=[], help='Perfetto JSON or JSON.GZ input')
    parser.add_argument('--top', type=int, default=8, help='Number of activity names to show per trace category')
    parser.add_argument('--format', default='markdown', choices=('markdown', 'json'))
    options = parser.parse_args(argv)
    if not options.reports and not options.trace:
        parser.error('provide at least one benchmark report or --trace')
    if options.top < 1:
        parser.error('--top must be positive')
    rows = [benchmark_row(path) for path in options.reports]
    traces = [trace_summary(path, options.top) for path in options.trace]
    if options.format == 'json':
        print(json.dumps(dict(benchmarks=rows, traces=traces), indent=2))
    else:
        sections = [*([_comparison(rows)] if rows else []), *([_traces(traces)] if traces else [])]
        print('\n\n'.join('\n'.join(section) for section in sections))


if __name__ == '__main__':
    main()
