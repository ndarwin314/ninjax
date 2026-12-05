"""Focused checks for benchmark configuration, timing, and GPU counter parsing."""
import json

import jax
import jax.numpy as jnp
import pytest

from tools.benchmark_execution import _arguments
from tools.benchmark_gpu_telemetry import GpuTelemetry
from tools.compare_execution_benchmarks import trace_summary
from tools.execution_benchmark import _latency, _mapped


def _choice(value, factor):
    """Use a branch whose predicate differs across batch lanes."""
    return jax.lax.cond(value > 0, jnp.multiply, jnp.add, value, factor)


@pytest.mark.parametrize('mapping', ['map', 'vmap'])
def test_batch_layouts_run_identical_inputs(mapping):
    """Batch transforms preserve the scalar results for divergent inputs."""
    values = jnp.array([-2, 2, 0])
    factors = jnp.array([4, 5, 6])
    actual = jax.jit(_mapped, static_argnums=(0, 1))(_choice, mapping, values, factors)
    assert jnp.array_equal(actual, jnp.array([2, 10, 6]))


def test_execution_arguments_reject_mislabeled_workload():
    """Scalar and component modes reject unsupported batching dimensions."""
    assert _arguments(['--batch-size', '2']).mapping == 'vmap'
    with pytest.raises(SystemExit):
        _arguments(['--mapping', 'scalar', '--batch-size', '2'])
    with pytest.raises(SystemExit):
        _arguments(['--target', 'observe', '--horizon', '2'])


def test_latency_distribution_uses_synchronized_samples():
    """Keep the tail as well as the central tendency of host latencies."""
    assert _latency([.003, .001, .002]) == dict(min=1, mean=2, p50=2, p95=3, max=3, samples=3)


def test_amd_telemetry_keeps_units_and_missing_metrics(tmp_path):
    """Read the selected AMD card and omit counters it does not expose."""
    device = tmp_path / 'card2' / 'device'
    device.mkdir(parents=True)
    for counter, value in {'vendor': '0x1002', 'gpu_busy_percent': '42', 'mem_info_vram_used': '123456'}.items():
        (device / counter).write_text(value)
    telemetry = GpuTelemetry(backend='amd', sysfs_root=tmp_path, interval_seconds=.2)
    telemetry.start()
    report = telemetry.stop()
    assert report['available'] and report['scope'] == 'device-wide'
    assert report['metrics']['gpu_utilization_percent']['mean'] == 42
    assert report['metrics']['vram_used_bytes']['max'] == 123456
    assert 'memory_utilization_percent' not in report['metrics']


def test_profile_keeps_device_time_union_and_launch_shape(tmp_path):
    """Overlapping dispatches contribute once to elapsed device time."""
    trace = tmp_path / 'fixture.json'
    trace.write_text(json.dumps({'traceEvents': [
        {'ph': 'M', 'pid': 1, 'name': 'process_name', 'args': {'name': '/device:GPU:0'}},
        {'ph': 'X', 'pid': 2, 'ts': 0, 'dur': 100, 'name': 'ninjax.warmed_invocation'},
        {'ph': 'X', 'pid': 1, 'ts': 0, 'dur': 20, 'name': 'clamp',
         'args': {'kernel_details': 'grid:1,1,1 block:4,1,1'}},
        {'ph': 'X', 'pid': 1, 'ts': 10, 'dur': 20, 'name': 'scatter',
         'args': {'kernel_details': 'grid:2,1,1 block:32,1,1'}},
    ]}))
    report = trace_summary(trace)
    assert report['gpu_kernel_union_ms'] == pytest.approx(.030)
    assert report['activities']['gpu_kernel']['sum_duration_ms'] == pytest.approx(.040)
    assert report['gpu_launch_dimensions']['single_block_fraction'] == .5
