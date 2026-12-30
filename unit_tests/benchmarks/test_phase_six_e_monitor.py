"""Verify telemetry distinguishes overlapping GPU work and transfer directions."""
import json

from tools.phase_six_e_monitor import Monitor, analyze_trace, summarize_samples


def test_trace_analysis_counts_device_events_only(tmp_path):
    """Avoid double counting host API calls and preserve incomplete byte counts."""
    events = [
        {'ph': 'M', 'pid': 1, 'name': 'process_name', 'args': {'name': '/device:GPU:0'}},
        {'ph': 'M', 'pid': 2, 'name': 'process_name', 'args': {'name': '/host:CPU'}},
        {'ph': 'X', 'pid': 1, 'ts': 0, 'dur': 10, 'name': 'kernel', 'args': {'hlo_module': 'battle'}},
        {'ph': 'X', 'pid': 1, 'ts': 5, 'dur': 10, 'name': 'MemcpyH2D',
         'args': {'memcpy_details': 'size:100 async:1'}},
        {'ph': 'X', 'pid': 1, 'ts': 20, 'dur': 5, 'name': 'MemcpyD2H', 'args': {}},
        {'ph': 'X', 'pid': 2, 'ts': 5, 'dur': 15, 'name': 'MemcpyH2D', 'args': {}},
        {'ph': 'X', 'pid': 2, 'ts': 4, 'dur': 12, 'name': 'ninjax.stage.damage'},
    ]
    path = tmp_path / 'trace.json'
    path.write_text(json.dumps({'traceEvents': events}))
    result = analyze_trace(path)
    assert result['devices'][0]['window_us'] == 25
    assert result['devices'][0]['busy_union_us'] == 20
    assert result['devices'][0]['idle_us'] == 5
    assert result['transfers']['H2D']['bytes'] == 100
    assert result['transfers']['H2D']['count'] == 1
    assert result['transfers']['D2H']['events_missing_byte_count'] == 1
    assert result['limitations']['transfer_bytes_incomplete']
    assert result['host_annotations']['ninjax.stage.damage']['duration_us'] == 12
    assert result['kernels_by_hlo_module']['battle']['count'] == 1


def test_no_gpu_events_reported(tmp_path):
    """Missing GPU profiler events must be visible to the benchmark operator."""
    path = tmp_path / 'trace.json'
    path.write_text('{"traceEvents": []}')
    result = analyze_trace(path)
    assert result['devices'] == []
    assert result['limitations']['no_gpu_events']


def test_monitor_collects_host_without_gpu(tmp_path, monkeypatch):
    """Capture a host sample even when GPU telemetry is unavailable."""
    monkeypatch.setattr('tools.phase_six_e_monitor.gpu_sample', lambda: {'devices': [], 'error': 'unavailable'})
    monitor = Monitor(tmp_path, interval=.01).start()
    monitor.checkpoint('compile', phase='A7')
    monitor.stop()
    samples = [json.loads(line) for line in (tmp_path / 'samples.jsonl').read_text().splitlines()]
    checkpoint = json.loads((tmp_path / 'checkpoints.jsonl').read_text())
    assert samples[0]['rss_bytes'] > 0
    assert samples[0]['gpu']['error'] == 'unavailable'
    assert checkpoint['name'] == 'compile'
    assert checkpoint['phase'] == 'A7'


def test_samples_exclude_compilation(tmp_path):
    """Restrict CPU, RSS and GPU aggregates to the measured interval."""
    path = tmp_path / 'samples.jsonl'
    rows = [dict(monotonic_seconds=i, process_cpu_seconds=i * 2,
                 rss_bytes=value, rss_anon_bytes=value, gpu={'devices': [
                     {'index': '0', 'memory.used': str(value), 'clocks.sm': 'N/A'}]})
            for i, value in enumerate([1000, 15, 25, 2000])]
    path.write_text(''.join(json.dumps(row) + '\n' for row in rows))
    summary = summarize_samples(path, 1, 2)
    assert summary['host_rss_bytes']['peak'] == 25
    assert summary['gpu0.memory.used']['mean'] == 20
    assert summary['mean_cpu_cores'] == 2
