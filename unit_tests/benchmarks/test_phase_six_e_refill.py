"""Focused checks for independent refill shards and rolling replacements."""
import json
from types import SimpleNamespace

import jax.numpy as jnp
import numpy as np
import pytest

from tools import event_refill, phase_six_e_worker, phase_six_pool
from tools.phase_six_e import Case


def test_rolling_pool_preserves_order_across_chunk_boundaries(monkeypatch):
    """Chunks may be consumed in different sizes without changing game IDs."""
    monkeypatch.setattr(phase_six_pool, 'gather_teams', lambda bank, ids: ids)
    monkeypatch.setattr(phase_six_pool, 'initialize', lambda teams, ids, seed: (jnp.asarray(ids),))
    pool = phase_six_pool.RollingPool(None, 20, 30, 4, 1, 2)
    pool.start_worker()
    try:
        for start, count in ((20, 3), (23, 4), (27, 3)):
            (ids,) = pool.get(start, count)
            np.testing.assert_array_equal(ids[:count], np.arange(start, start + count))
            assert ids.shape == (4,)
    finally:
        pool.close()
    assert pool.statistics()['consumed_games'] == 10
    assert pool.statistics()['high_water_chunks'] <= 2


@pytest.mark.parametrize("defer", [False, True])
def test_shard_global_ids_and_barriers(tmp_path, monkeypatch, defer):
    """Warm parity precedes timing and completed traces use global game IDs."""
    events = []
    class Barrier:
        def wait(self):
            events.append('barrier')
        def abort(self):
            events.append('abort')
    class Action:
        transformation = np.zeros(2, dtype=np.uint8)
        def encode(self):
            return np.zeros((2, 4), dtype=np.uint8)
    initial = SimpleNamespace()
    after = SimpleNamespace(battle=SimpleNamespace(events=SimpleNamespace(
        count=np.zeros(2, dtype=np.uint8), overflow=np.zeros(2, dtype=bool))),
        phase=np.full(2, int(event_refill.Phase.TERMINAL)))
    timestep = SimpleNamespace(extras={'legal_action_mask': None, 'tera_action_mask': None})
    monkeypatch.setattr(event_refill, 'gather_teams', lambda bank, ids: ids)
    monkeypatch.setattr(event_refill, 'initialize', lambda teams, ids, seed: (initial, None, None))
    monkeypatch.setattr(event_refill, 'replace_lanes', lambda original, *args: original)
    monkeypatch.setattr(event_refill, 'select', lambda state, legal, tera, ids, policies, seed, steps: Action())
    monkeypatch.setattr(event_refill, 'check_first', lambda inputs, outputs: events.append('parity') or 3)
    monkeypatch.setattr(event_refill.jax, 'block_until_ready', lambda value: value)
    monkeypatch.setattr(event_refill.jax, 'device_get', lambda value: value)
    monkeypatch.setattr(event_refill, 'record', lambda counts, batches, policies, occupied, active: batches.append([2] + [0] * len(event_refill.CAPS)))
    monkeypatch.setattr(event_refill, 'summarize', lambda counts: {'decisions': 4})
    monkeypatch.setattr(event_refill.jax, 'devices', lambda: [SimpleNamespace(device_kind='fake')])
    options = SimpleNamespace(width=2, refill_chunk=2, game_start=5, output=tmp_path,
                              games=4, target=100, host_markers=True, defer_refill=defer, start_barrier=Barrier(),
                              batch_hook=lambda iteration, active: events.append('batch'),
                              collect_host_timing=True)
    event_refill.collect_refill(options, None, 4, 0,
        runner_factory=lambda *args: lambda state, action: (after, timestep, np.ones(2, dtype=bool)))
    assert events == ['parity', 'barrier', 'batch', 'batch', 'barrier']
    with np.load(tmp_path / 'refill-trace.npz') as trace:
        np.testing.assert_array_equal(trace['ids'][0], [5, 6])
    summary = json.loads((tmp_path / 'summary.json').read_text())
    assert summary['game_start'] == 5 and summary['games'] == 4
    assert summary['timed_start'] < summary['timed_end']
    assert summary['selection_dispatch_seconds'] >= 0
    assert summary['readback_wait_seconds'] >= 0
    overhead = summary['overhead_seconds']
    assert set(overhead) == {'setup', 'pool_initialization', 'state_initialization',
                             'runner_factory', 'auxiliary_warmup', 'warm_step',
                             'parity_check', 'start_barrier', 'end_barrier',
                             'observer', 'batch_hook', 'trace_assembly',
                             'trace_serialization', 'report_preparation'}
    assert all(value >= 0 for value in overhead.values())
    assert overhead['observer'] == 0
    assert overhead['pool_initialization'] == 0
    assert summary['parity_leaves'] == 3
    markers = json.loads((tmp_path / "host-markers.json").read_text())
    assert summary["defer_refill"] is defer
    assert [item["replacements"] for item in markers] == [2, 0]
    assert markers[0]["received"] <= markers[0]["refill_submitted"] <= markers[0]["end"]
    assert markers[-1]["end"] <= summary["timed_end"]


def test_window_reports_overlapping_shard_overheads(tmp_path, monkeypatch):
    """Validation and each shard's host times stay distinct from elapsed time."""
    monkeypatch.setattr(phase_six_e_worker, 'GAMES', 4)
    monkeypatch.setattr(phase_six_e_worker, 'DECISIONS', 4)
    monkeypatch.setattr(phase_six_e_worker, 'validate_trace', lambda *args: 2)
    stats = iter([{'hits': 2, 'entries': 1}, {'hits': 4, 'entries': 2}])
    monkeypatch.setattr(phase_six_e_worker, 'parity_cache_stats', lambda: next(stats))

    def shard(self, index, start, count, bank, seed, batches):
        """Return distinct host timings and overlapping execution windows."""
        return dict(complete=True, parity_leaves=3, pooled={'decisions': 2}, cache=True,
                    lane_slots=2, replayed=0, timed_start=10.0 + index,
                    timed_end=12.0 + index, overhead_seconds={'parity_check': index + 1.0})

    monkeypatch.setattr(phase_six_e_worker.Window, 'shard', shard)
    session = SimpleNamespace(options=SimpleNamespace(output=tmp_path),
                              output_tree=SimpleNamespace(num_leaves=3),
                              compiler=SimpleNamespace(events={}))
    monitor = SimpleNamespace(checkpoint=lambda *args, **kwargs: None)
    window = phase_six_e_worker.Window(session, monitor, Case('sample', 2, 2), 'complete')
    window.output.mkdir(parents=True)
    result = window.measure(None, None, 0)
    assert result['timed_seconds'] == 3.0
    assert result['shard_overhead_seconds'] == [{'parity_check': 1.0}, {'parity_check': 2.0}]
    assert len(result['shard_validation_seconds']) == 2
    assert result['validation_seconds'] >= sum(result['shard_validation_seconds'])
    assert result['parity_cache']['delta'] == {'hits': 2, 'entries': 1}
