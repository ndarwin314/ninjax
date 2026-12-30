"""Measure event-only donation after rollback has relinquished all other readers."""
import argparse
import json
from pathlib import Path
import resource
from time import perf_counter

import jax
import numpy as np

from ninjax.records.events import CAPACITY, PACKED_EVENTS, EventBuffer
from ninjax.records.pending import commit_pending
from tools.phase_six_g import fixture, oracle, prepare


def screen(width, size, repeats):
    """Time the same non-switch commit on freshly owned history with and without donation."""
    start = perf_counter()
    history, (enabled, data, hp, slot, _) = fixture(width, size, .25)
    counts = enabled.sum(axis=1, dtype=np.int32)
    valid = np.arange(size) < counts[:, None]
    switch = history.apparent_switch_to
    rows = np.minimum(history.count[:, None] + np.arange(size), CAPACITY-1)
    unchanged = np.take_along_axis(switch, rows, axis=1)
    expected = oracle(history, (valid, data, hp, slot, unchanged))
    block = EventBuffer(data, hp, counts, np.zeros(width, bool), slot, np.zeros_like(slot))
    block = jax.block_until_ready(jax.device_put(block))
    result = dict(size=size, setup_s=perf_counter()-start, cases=[])
    compiled = []
    for donate in (False, True):
        fresh = prepare(history, 'R0')
        start = perf_counter()
        lower = jax.jit(jax.vmap(commit_pending), donate_argnums=(0,) if donate else ()).lower(fresh, block)
        mid = perf_counter()
        exe = lower.compile()
        end = perf_counter()
        actual = jax.block_until_ready(exe(fresh, block))
        warm = perf_counter()
        for x, y in zip(jax.tree.leaves(actual), jax.tree.leaves(expected), strict=True):
            np.testing.assert_array_equal(x, y)
        stats = exe.memory_analysis()
        result['cases'].append(dict(donate=donate, lower_s=mid-start, build_s=end-mid,
                                    warmup_s=warm-end, alias=stats.alias_size_in_bytes,
                                    temp=stats.temp_size_in_bytes, samples_ms=[]))
        compiled.append(exe)
    for i in range(repeats):
        for j in (i % 2, 1-i % 2):
            fresh = prepare(history, 'R0')
            start = perf_counter()
            actual = jax.block_until_ready(compiled[j](fresh, block))
            result['cases'][j]['samples_ms'].append(1000*(perf_counter()-start))
    for row in result['cases']:
        row['median_ms'] = float(np.median(row['samples_ms']))
    return result


def main():
    """Screen the Fling, Cotton Down and ability lifecycle block sizes."""
    parser = argparse.ArgumentParser()
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    if not PACKED_EVENTS or CAPACITY != 32:
        parser.error('Use packed 32 events')
    start = perf_counter()
    report = dict(cache=jax.config.jax_compilation_cache_dir, cache_enabled=jax.config.jax_enable_compilation_cache,
                  width=65536, cases=[screen(65536, size, 30) for size in (1, 3, 16)])
    report.update(wall_s=perf_counter()-start, peak_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    args.output.write_text(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()
