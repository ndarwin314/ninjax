"""Benchmark synchronized Ninjax execution, with optional GPU and branch profiling.

Run one configuration per fresh process. Use --stage trace for branch analysis
without backend compilation, or --stage lower to inspect the transformed IR.
"""
import argparse
import json
import math
import os
from pathlib import Path
import resource
import sys
import threading
import time


sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

TARGETS = ('step', 'hit', 'multi_hit', 'field', 'observe', 'before_move', 'status_move')


def _arguments(argv=None):
    """Validate dimensions and resources before allocating a JAX workload."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--backend', choices=('auto', 'cpu', 'gpu'), default='auto')
    parser.add_argument('--device-index', type=int, default=0)
    parser.add_argument('--gpu-pci-id', help='PCI address used to match the telemetry device')
    parser.add_argument('--target', choices=TARGETS, default='step')
    parser.add_argument('--mapping', choices=('scalar', 'vmap', 'map'), default='vmap')
    parser.add_argument('--batch-size', type=int, default=1)
    parser.add_argument('--workload', choices=('single', 'multi', 'mixed'), default='single')
    parser.add_argument('--horizon', type=int, default=1, help='Public decisions per lane, using scan when larger than one')
    parser.add_argument('--stage', choices=('trace', 'lower', 'compile', 'run'), default='run')
    parser.add_argument('--latency-samples', type=int, default=20)
    parser.add_argument('--seconds', type=float, default=3., help='Minimum warmed throughput window')
    parser.add_argument('--inflight', type=int, default=4, help='Number of independent invocations queued before a barrier')
    parser.add_argument('--rss-limit-mib', type=int, default=6656)
    parser.add_argument('--cpu-count', type=int, default=2, help='Limit compiler/runtime affinity, or zero to inherit')
    parser.add_argument('--telemetry-interval', type=float, default=.1)
    parser.add_argument('--branch-samples', type=int, default=0, help='Independent scalar shadow executions')
    parser.add_argument('--profile-dir', type=Path, help='Capture a separate warmed JAX/Perfetto trace')
    parser.add_argument('--profile-invocations', type=int, default=4)
    parser.add_argument('--output', type=Path, help='Write a JSON report, updated at every preparation stage')
    options = parser.parse_args(argv)
    if min(options.batch_size, options.horizon, options.latency_samples, options.inflight,
           options.profile_invocations) < 1:
        parser.error('batch size, horizon, latency samples, inflight and profile invocations must be positive')
    if min(options.device_index, options.rss_limit_mib, options.cpu_count, options.branch_samples) < 0:
        parser.error('device index, CPU count, RSS limit and branch samples must be nonnegative')
    if not all(math.isfinite(x) and x > 0 for x in (options.seconds, options.telemetry_interval)):
        parser.error('seconds and telemetry interval must be finite and positive')
    if options.mapping == 'scalar' and options.batch_size != 1:
        parser.error('scalar mapping requires batch size 1')
    if options.target != 'step' and options.horizon != 1:
        parser.error('a multi-decision horizon requires the public step target')
    return options


def _report(result, path, phase):
    """Persist the last completed phase before a potentially expensive operation."""
    result['phase'] = phase
    result['peak_rss_mib'] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024
    if path is not None:
        path.parent.mkdir(parents=True, exist_ok=True)
        temporary = path.with_suffix(path.suffix + f'.{threading.get_ident()}.tmp')
        temporary.write_text(json.dumps(result, indent=2) + '\n')
        temporary.replace(path)
    print(json.dumps({'phase': phase, 'peak_rss_mib': result['peak_rss_mib']}), file=sys.stderr, flush=True)


def _watch_rss(limit, result, path):
    """Stop the worker at the configured resident memory guard."""
    while True:
        if resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024 > limit:
            try:
                _report({**result, 'last_completed_phase': result['phase']}, path, 'rss_limit_exceeded')
            finally:
                os._exit(137)
        time.sleep(.05)


def main(argv=None):
    """Run the benchmark with a cold persistent cache and optional RSS guard."""
    options = _arguments(argv)
    resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
    if options.cpu_count:
        os.sched_setaffinity(0, sorted(os.sched_getaffinity(0))[:options.cpu_count])
    os.environ['JAX_ENABLE_COMPILATION_CACHE'] = 'false'
    os.environ.pop('JAX_COMPILATION_CACHE_DIR', None)
    if options.backend == 'cpu':
        os.environ['JAX_PLATFORMS'] = 'cpu'
    elif options.backend == 'gpu' and options.branch_samples and 'JAX_PLATFORMS' not in os.environ:
        # Automatic backend registration includes CPU for the shadow replay.
        os.environ['JAX_PLATFORMS'] = ''
    configuration = {key: str(value) if isinstance(value, Path) else value for key, value in vars(options).items()}
    result = {'configuration': configuration}
    _report(result, options.output, 'starting')
    if options.rss_limit_mib:
        threading.Thread(target=_watch_rss, args=(options.rss_limit_mib, result, options.output), daemon=True).start()
    try:
        from tools.execution_benchmark import benchmark

        benchmark(options, result, _report)
    except (RuntimeError, ValueError, MemoryError) as error:
        result['error'] = str(error)
        _report(result, options.output, 'error')
        raise
    _report(result, options.output, 'complete')
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
