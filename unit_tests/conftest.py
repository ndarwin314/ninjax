"""Enable JIT for ordinary mechanics and opt into expensive integration checks."""
import os
from pathlib import Path

import jax
import pytest


_CPU_HOIST_THRESHOLD = 'xla_cpu_small_while_loop_byte_threshold'
_TESTING_XLA_FLAG = f'--xla_backend_extra_options={_CPU_HOIST_THRESHOLD}=65536'


def pytest_addoption(parser):
    """Expose compiled validation, compilation mode, caching and diagnostics."""
    parser.addoption('--run-jit', action='store_true', default=False,
                     help='Include expensive JIT/transformation and compiled battle tests')
    parser.addoption('--run-batched', action='store_true', default=False,
                     help='Include batched and scanned tests for major checkpoints')
    parser.addoption('--no-jax-compilation-cache', action='store_true',
                     help='Disable the persistent JAX cache for this test process')
    parser.addoption('--jax-explain-cache-misses', action='store_true',
                     help='Log JAX tracing cache-miss reasons and compilation timings')
    parser.addoption('--jax-compile-mode', choices=('testing', 'production'), default='testing',
                     help='Use the faster CPU compile threshold or the production XLA defaults')


def pytest_configure(config):
    """Set process-wide XLA flags and cache policy before backend initialization."""
    if config.getoption('--jax-compile-mode') == 'testing':
        flags = os.environ.get('XLA_FLAGS', '').strip()
        # XLA also accepts a flags-file path. Preserve that and explicit thresholds.
        if (not flags or flags.startswith('-')) and _CPU_HOIST_THRESHOLD not in flags:
            os.environ['XLA_FLAGS'] = f'{flags} {_TESTING_XLA_FLAG}'.strip()
    enabled = not config.getoption('--no-jax-compilation-cache')
    cache_dir = str(Path(__file__).resolve().parents[1] / '.profiling' / 'jax-cache')
    # Export settings for ordinary test subprocesses. Compilation benchmarks
    # independently force caching off before constructing their fixtures.
    os.environ['JAX_ENABLE_COMPILATION_CACHE'] = str(enabled).lower()
    if enabled:
        os.environ['JAX_COMPILATION_CACHE_DIR'] = cache_dir
    else:
        os.environ.pop('JAX_COMPILATION_CACHE_DIR', None)
    jax.config.update('jax_enable_compilation_cache', enabled)
    jax.config.update('jax_compilation_cache_dir', cache_dir if enabled else None)
    if config.getoption('--jax-explain-cache-misses'):
        os.environ['JAX_EXPLAIN_CACHE_MISSES'] = 'true'
        os.environ['JAX_LOG_COMPILES'] = 'true'
        jax.config.update('jax_explain_cache_misses', True)
        jax.config.update('jax_log_compiles', True)


def pytest_report_header(config):
    """Report the compilation mode, effective flags and persistent-cache policy."""
    return (f'JAX compilation mode: {config.getoption("--jax-compile-mode")}; '
            f'XLA_FLAGS: {os.environ.get("XLA_FLAGS") or "(defaults)"}\n'
            f'JAX persistent cache: {jax.config.jax_enable_compilation_cache}; '
            f'directory: {jax.config.jax_compilation_cache_dir}; '
            f'cache-miss explanations: {jax.config.jax_explain_cache_misses}')


def pytest_ignore_collect(collection_path, config):
    """Keep checkpoint tests out of ordinary collection and module imports."""
    return (collection_path == Path(__file__).parent / 'batched'
            and not config.getoption('--run-batched'))


def pytest_collection_modifyitems(config, items):
    """Deselect compiled checks unless requested, preserving normal -k/-m filters."""
    selected, deferred = [], []
    for item in items:
        batched = Path(__file__).parent / 'batched' in item.path.parents
        if batched:
            item.add_marker(pytest.mark.batched)
        jit = item.get_closest_marker('jit') is not None
        run = (config.getoption('--run-batched') if batched
               else config.getoption('--run-jit') or not jit)
        (selected if run else deferred).append(item)
    items[:] = selected
    config.hook.pytest_deselected(items=deferred)


@pytest.fixture(autouse=True)
def execution_mode(request):
    """Enable JIT for ordinary tests and preserve checkpoint test modes."""
    batched = request.node.get_closest_marker('batched') is not None
    compiled = not batched or request.node.get_closest_marker('jit') is not None
    with jax.disable_jit(not compiled):
        yield
