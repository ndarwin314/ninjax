"""Exercise experiment planning and preservation of failed benchmark reports."""
import gzip
import json
from pathlib import Path
import subprocess

from tools import benchmark_cuda_batch as batch


def options(tmp_path, monkeypatch):
    """Create default options without touching GPU resources."""
    monkeypatch.setattr('sys.argv', ['batch', '--output', str(tmp_path / 'run')])
    return batch.arguments()


def test_plan_has_unique_queue_control_and_no_duplicate_cases(tmp_path, monkeypatch):
    """Queue-only experiments use the optimized entry point at paired widths."""
    config = options(tmp_path, monkeypatch)
    plan = [batch.make_case(config, case) for case in batch.experiments(config)]
    assert len(plan) == len({case['label'] for case in plan}) == 15
    queued = [case for case in plan if case['schedule'] == 'queue-only']
    assert [case['width'] for case in queued] == [4096, 8192]
    assert all('tools.benchmark_optimized_step' in case['command'] and
               '--queue-only' in case['command'] for case in queued)
    assert all(case['environment']['JAX_ENABLE_COMPILATION_CACHE'] == 'false' for case in plan)
    assert not config.output.exists()


def test_failed_and_timed_out_cases_keep_partial_report(tmp_path, monkeypatch):
    """A failed process retains its partial phase, counters, and diagnostic log."""
    config = options(tmp_path, monkeypatch)
    config.output.mkdir()
    case = batch.make_case(config, ('baseline', 2048, 'on', None))
    Path(case['report']).write_text(json.dumps({'phase': 'damage_lowered', 'peak_rss_mib': 123}))

    def fail(command, *, env, stdout, stderr, timeout, check):
        """Stand in for an unsuccessful benchmark process."""
        assert env['JAX_ENABLE_COMPILATION_CACHE'] == 'false'
        assert 'JAX_COMPILATION_CACHE_DIR' not in env
        stdout.write('diagnostic\n')
        return subprocess.CompletedProcess(command, 137)

    monkeypatch.setenv('JAX_COMPILATION_CACHE_DIR', '/tmp/stale-cache')
    monkeypatch.setattr(batch.subprocess, 'run', fail)
    row = batch.run_case(case, 10)
    assert row['exit_status'] == '137'
    assert row['phase'] == 'damage_lowered'
    assert row['peak_rss_mib'] == 123
    assert Path(case['log']).read_text() == 'diagnostic\n'

    def timeout(command, **kwargs):
        """Stand in for a benchmark exceeding its time limit."""
        raise subprocess.TimeoutExpired(command, 10)

    monkeypatch.setattr(batch.subprocess, 'run', timeout)
    row = batch.run_case(case, 10)
    assert row['exit_status'] == 'timeout'
    assert row['phase'] == 'damage_lowered'


def test_phase_two_controls_and_capacity(tmp_path, monkeypatch):
    """Keep each candidate isolated and the repeated control comparable."""
    plan = batch.phase_two(options(tmp_path, monkeypatch))
    assert len({case['report'] for case in plan}) == len(plan) == 9
    assert [case['width'] for case in plan] == [20480] * 6 + [22528, 23552, 24576]
    commands = [case['command'] for case in plan]
    assert [cmd[cmd.index('--experiment') + 1] for cmd in commands] == [
        'control', 'scalar-stats', 'hybrid', 'donate', 'fusion', 'control',
        'control', 'control', 'control']
    assert all('--release-buffers' in cmd for cmd in commands)
    assert all(case['environment']['JAX_ENABLE_COMPILATION_CACHE'] == 'false' for case in plan)


def test_phase_three_single_measurements(tmp_path, monkeypatch):
    """Use one control oracle and one timed window per isolated candidate."""
    plan = batch.phase_three_a(options(tmp_path, monkeypatch))
    assert [c['schedule'] for c in plan] == [
        'control', 'fusion-donate', 'events-64', 'events-32', 'events-16', 'events-off', 'grouped']
    assert len({c['report'] for c in plan}) == 7
    for i, case in enumerate(plan):
        cmd = case['command']
        assert cmd[cmd.index('--timing-repeats') + 1] == '1'
        assert cmd[cmd.index('--profile-invocations') + 1] == '1'
        assert cmd[-2] == ('--load-reference' if i else '--save-reference')
        assert cmd[-1] == plan[0]['command'][-1]
        assert case['diagnostic'] == (case['environment']['NINJAX_BENCH_EVENT_CAPACITY'] != '128')


def test_profile_counts_only_warmed_device_copies(tmp_path):
    """Exclude host copies and trace initialization from the diagnostic."""
    events = [
        {'name': 'process_name', 'pid': 1, 'args': {'name': '/device:GPU:0'}},
        {'name': 'ninjax.warmed_invocation', 'ts': 100, 'dur': 1000},
    ]
    for pid, ts, size in [(1, 90, 704), (2, 140, 704), (1, 200, 704), (1, 500, 64)]:
        events.append({'name': 'MemcpyD2D', 'pid': pid, 'ts': ts, 'dur': 25,
                       'args': {'memcpy_details': f'size:{size} dest:0'}})
    with gzip.open(tmp_path / 'perfetto_trace.json.gz', 'wt') as stream:
        json.dump({'traceEvents': events}, stream)
    assert batch.copy_metrics(tmp_path, 1, 16, columns=6)["event_size_copies"] == 0
    assert batch.copy_metrics(tmp_path, 1, 16) == {
        'd2d_bytes': 768, 'event_size_copies': 1, 'event_size_copy_ms': 0.025}


def test_phase_three_b_pairs_layouts_at_each_capacity(tmp_path, monkeypatch):
    """Only storage layout should vary within each pair at the anchor width."""
    plan = batch.phase_three_b(options(tmp_path, monkeypatch))
    assert len(plan) == len({case['report'] for case in plan}) == 16
    for capacity in (16, 32, 40, 48, 64, 128):
        pair = [case for case in plan if case['width'] == 20480 and case['capacity'] == capacity
                and 'fusion-donate' not in case['command']]
        assert [case['environment']['NINJAX_BENCH_PACKED_EVENTS'] for case in pair] == ['0', '1']
        assert all(case['diagnostic'] == (capacity != 128) for case in pair)
    for i, case in enumerate(plan):
        cmd = case['command']
        assert cmd[cmd.index('--timing-repeats') + 1] == '1'
        assert cmd[-2] == ('--load-reference' if i else '--save-reference')
        assert cmd[-1] == plan[0]['command'][-1]
    assert [case['width'] for case in plan[-2:]] == [24576, 28672]
