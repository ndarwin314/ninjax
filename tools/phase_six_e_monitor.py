"""Host and GPU monitoring and bounded JAX trace summaries for Phase 6E."""
from collections import defaultdict
import gzip
import json
from pathlib import Path
import re
import resource
import subprocess
import threading
import time

import jax


def _proc_values(path):
    """Read Linux key/value memory counters in bytes when available."""
    try:
        values = {}
        for line in Path(path).read_text().splitlines():
            key, _, rest = line.partition(':')
            fields = rest.split()
            if fields and fields[0].isdigit():
                values[key] = int(fields[0]) * (1024 if len(fields) > 1 and fields[1] == 'kB' else 1)
        return values
    except OSError:
        return {}


def host_sample():
    """Sample process RSS, CPU time, system memory and cgroup limits."""
    status = _proc_values('/proc/self/status')
    memory = _proc_values('/proc/meminfo')
    result = {'time_unix': time.time(), 'monotonic_seconds': time.perf_counter(),
              'process_cpu_seconds': time.process_time(),
              'rss_bytes': status.get('VmRSS'), 'rss_anon_bytes': status.get('RssAnon'),
              'rss_file_bytes': status.get('RssFile'), 'rss_shared_bytes': status.get('RssShmem'),
              'rss_peak_bytes': resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024,
              'system_available_bytes': memory.get('MemAvailable'), 'system_total_bytes': memory.get('MemTotal')}
    for label, path in [('cgroup_memory_current', '/sys/fs/cgroup/memory.current'),
                        ('cgroup_memory_max', '/sys/fs/cgroup/memory.max'),
                        ('cgroup_cpu_max', '/sys/fs/cgroup/cpu.max')]:
        try:
            result[label] = Path(path).read_text().strip()
        except OSError:
            result[label] = None
    return result


def gpu_sample():
    """Query GPU utilization and memory without installing an NVML dependency."""
    fields = ('index', 'memory.used', 'memory.total', 'utilization.gpu', 'utilization.memory',
              'power.draw', 'temperature.gpu', 'clocks.sm', 'clocks.mem')
    try:
        output = subprocess.run(['nvidia-smi', '--query-gpu=' + ','.join(fields),
                                 '--format=csv,noheader,nounits'], check=True,
                                capture_output=True, text=True, timeout=5).stdout
        return {'devices': [dict(zip(fields, (s.strip() for s in row.split(',')), strict=True))
                            for row in output.splitlines() if row.strip()], 'error': None}
    except (OSError, subprocess.SubprocessError, ValueError) as exc:
        return {'devices': [], 'error': str(exc)}


def allocator_stats():
    """Get allocator counters exposed by JAX for each local device."""
    try:
        return [{'device': str(device), 'stats': device.memory_stats()} for device in jax.local_devices()]
    except Exception as exc:  # Availability varies across JAX backends.
        return {'error': str(exc)}


def _merged_duration(intervals):
    """Return the length of the union of timestamp intervals in microseconds."""
    ordered = sorted(intervals)
    if not ordered:
        return 0.0
    start, end = ordered[0]
    total = 0.0
    for left, right in ordered[1:]:
        if left <= end:
            end = max(end, right)
        else:
            total += end - start
            start, end = left, right
    return total + end - start


def analyze_trace(path):
    """Summarize actual device events in a Chrome JSON trace.

    Durations are microseconds. Idle is measured only between the first and
    last recorded GPU events. Per-kernel durations can overlap across streams.
    """
    path = Path(path)
    with (gzip.open(path, 'rt') if path.suffix == '.gz' else path.open()) as stream:
        raw = json.load(stream)
    events = raw.get('traceEvents', []) if isinstance(raw, dict) else raw
    devices = {event.get('pid'): event.get('args', {}).get('name') for event in events
               if event.get('ph') == 'M' and event.get('name') == 'process_name'
               and '/device:GPU:' in event.get('args', {}).get('name', '')}
    intervals = defaultdict(list)
    kernels = defaultdict(lambda: {'count': 0, 'duration_us': 0.0})
    modules = defaultdict(lambda: {'count': 0, 'duration_us': 0.0})
    transfers = {direction: {'count': 0, 'duration_us': 0.0, 'bytes': 0,
                              'events_missing_byte_count': 0} for direction in ('H2D', 'D2H', 'D2D')}
    graph_launches = {}
    graph_ids = set()
    device_us = graph_us = 0.0
    for event in events:
        if (event.get("ph") == "X" and event.get("pid") not in devices
                and event.get("name", "").startswith("cuGraphLaunch")):
            args = event.get("args", {})
            if args.get("cuda_graph_id") and args.get("correlation_id") is not None:
                graph_launches[args["correlation_id"]] = args["cuda_graph_id"]
    unknown = 0
    host_annotations = defaultdict(lambda: {'count': 0, 'duration_us': 0.0})
    for event in events:
        name = event.get('name', '')
        duration = event.get('dur')
        if (event.get('ph') == 'X' and event.get('pid') not in devices
                and name.startswith('ninjax.') and isinstance(duration, (int, float))):
            host_annotations[name]['count'] += 1
            host_annotations[name]['duration_us'] += duration
        if event.get('ph') != 'X' or event.get('pid') not in devices:
            continue
        duration = event.get('dur')
        start = event.get('ts')
        if not isinstance(duration, (int, float)) or not isinstance(start, (int, float)) or duration < 0:
            continue
        intervals[event['pid']].append((start, start + duration))
        name = event.get('name', '')
        args = event.get('args', {})
        graph = args.get("cuda_graph_id") or graph_launches.get(args.get("correlation_id"))
        device_us += duration
        if graph:
            graph_ids.add(graph)
            graph_us += duration
        direction = next((kind for kind in transfers if f'Memcpy{kind}'.lower() in name.lower()), None)
        if direction:
            row = transfers[direction]
            row['count'] += 1
            row['duration_us'] += duration
            match = re.search(r'\bsize:(\d+)', str(args.get('memcpy_details', '')))
            if match:
                row['bytes'] += int(match.group(1))
            else:
                row['events_missing_byte_count'] += 1
        elif 'memcpy' in name.lower() or 'memset' in name.lower():
            unknown += 1
        else:
            for collection, key in ((kernels, name), (modules, args.get('hlo_module', 'unattributed'))):
                collection[key]['count'] += 1
                collection[key]['duration_us'] += duration
    utilization = []
    for pid, segments in intervals.items():
        start = min(left for left, _ in segments)
        end = max(right for _, right in segments)
        span = end - start
        busy = _merged_duration(segments)
        utilization.append({'device': devices[pid], 'window_us': span, 'busy_union_us': busy,
                            'idle_us': max(0.0, span - busy),
                            'idle_fraction': (span - busy) / span if span else None})
    return {'trace': str(path), 'devices': utilization, 'transfers': transfers,
            'kernels_by_name': dict(sorted(kernels.items(), key=lambda x: x[1]['duration_us'], reverse=True)),
            'kernels_by_hlo_module': dict(sorted(modules.items(), key=lambda x: x[1]['duration_us'], reverse=True)),
            'host_annotations': dict(host_annotations),
            'cuda_graphs': dict(ids=len(graph_ids), correlated_launches=len(graph_launches),
                                graph_us=graph_us, device_us=device_us,
                                duration_fraction=graph_us / device_us if device_us and graph_ids else None),
            'unknown_copy_or_memset_count': unknown,
            'limitations': {'no_gpu_events': not bool(utilization),
                            'transfer_bytes_incomplete': any(row['events_missing_byte_count'] for row in transfers.values()),
                            'no_transfers_seen': not any(row['count'] for row in transfers.values()),
                            'idle_window': 'first to last GPU event, excludes trace edges',
                            'durations_can_overlap': True}}


class Monitor:
    """Sample process and GPU telemetry in a background thread."""

    def __init__(self, output_dir, interval=1.0):
        """Configure a writable telemetry directory and sample period."""
        if interval <= 0:
            raise ValueError('interval must be positive')
        self.output = Path(output_dir)
        self.output.mkdir(parents=True, exist_ok=True)
        self.interval = interval
        self._stop = threading.Event()
        self._lock = threading.Lock()
        self._thread = None
        self._trace_active = False

    def _write(self, name, row):
        """Append one thread-safe JSON line."""
        with self._lock, (self.output / name).open('a') as stream:
            stream.write(json.dumps(row, default=str) + '\n')

    def _sample_loop(self):
        """Keep monitoring until signaled to stop."""
        while not self._stop.is_set():
            sample = host_sample()
            sample['gpu'] = gpu_sample()
            self._write('samples.jsonl', sample)
            self._stop.wait(self.interval)

    def start(self):
        """Start background sampling and return this monitor."""
        if self._thread is not None:
            raise RuntimeError('monitor already started')
        self._thread = threading.Thread(target=self._sample_loop, daemon=True, name='phase-six-e-monitor')
        self._thread.start()
        return self

    def checkpoint(self, name, **fields):
        """Record a named phase boundary and JAX allocator statistics."""
        rollup = _proc_values('/proc/self/smaps_rollup')
        self._write('checkpoints.jsonl', {'name': name, **host_sample(), 'pss_bytes': rollup.get('Pss'),
                                         'jax_allocator': allocator_stats(), **fields})

    def start_trace(self, label):
        """Start a short JAX profiler capture outside timed benchmark runs."""
        if self._trace_active:
            raise RuntimeError('trace already active')
        if not re.fullmatch(r'[A-Za-z0-9_.-]+', label) or label in ('.', '..'):
            raise ValueError('invalid trace label')
        self._trace_dir = self.output / 'traces' / label
        if self._trace_dir.exists():
            raise FileExistsError(self._trace_dir)
        self._trace_dir.mkdir(parents=True)
        jax.profiler.start_trace(str(self._trace_dir), create_perfetto_trace=True)
        self._trace_active = True

    def stop_trace(self):
        """Stop the capture and summarize the generated Perfetto GPU trace."""
        if not self._trace_active:
            raise RuntimeError('trace is not active')
        try:
            jax.profiler.stop_trace()
        finally:
            self._trace_active = False
        paths = sorted(self._trace_dir.rglob('perfetto_trace.json.gz'))
        if len(paths) != 1:
            result = {'error': f'expected one Perfetto trace, found {len(paths)}', 'no_gpu_events': True}
        else:
            try:
                result = analyze_trace(paths[0])
            except (OSError, ValueError, KeyError) as exc:
                result = {'error': str(exc), 'no_gpu_events': True}
        (self._trace_dir / 'trace-summary.json').write_text(json.dumps(result, indent=2))
        return result

    def stop(self):
        """Stop the sampler and close any active trace."""
        if self._trace_active:
            self.stop_trace()
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=7)
            self._thread = None


def summarize_samples(path, start, end):
    """Restrict sampled utilization and memory to one unprofiled timing window."""
    rows = []
    with Path(path).open() as stream:
        for line in stream:
            if not line.endswith('\n'):
                continue
            sample = json.loads(line)
            if start <= sample['monotonic_seconds'] <= end:
                rows.append(sample)
    metrics = {'host_rss_bytes': [r['rss_bytes'] for r in rows],
               'host_anon_bytes': [r['rss_anon_bytes'] for r in rows]}
    for row in rows:
        for device in row['gpu']['devices']:
            for key, value in device.items():
                if key == 'index':
                    continue
                try:
                    number = float(value)
                except ValueError:
                    continue
                metrics.setdefault(f"gpu{device['index']}.{key}", []).append(number)
    result = {'samples': len(rows)}
    for name, values in metrics.items():
        available = [v for v in values if v is not None]
        if available:
            result[name] = dict(mean=sum(available) / len(available), peak=max(available))
    if len(rows) > 1:
        duration = rows[-1]['monotonic_seconds'] - rows[0]['monotonic_seconds']
        result['mean_cpu_cores'] = (rows[-1]['process_cpu_seconds'] - rows[0]['process_cpu_seconds']) / duration
    return result
