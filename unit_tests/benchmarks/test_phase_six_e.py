"""Exercise the Phase 6E plan, concurrent accounting and trajectory checks."""
import json
from types import SimpleNamespace

import numpy as np
import pytest

from tools import phase_six_e_worker as worker
from tools.phase_six_e import (Case, EXTENDED, GAMES, WINDOW, cases, check_coverage,
                               partitions, validate_trace)


def test_schedule_and_coverage():
    """Share the baseline, preserve complete partitions and guard steady coverage."""
    plan = cases("all")
    assert [case.name for case in plan] == [
        "E0", "E1", "E2", "E3", "E4", "F3", "E0-repeat", "F1", "F4", "F2", "F5"]
    assert cases("6E.1") == [plan[0]]
    for case in plan:
        ranges = partitions(GAMES, case.workers)
        assert sum(n for _, n in ranges) == GAMES
        assert all(a + n == b for (a, n), (b, _) in zip(ranges, ranges[1:]))
        assert check_coverage(np.full(EXTENDED, WINDOW), case) == [case.width] * case.workers
    with pytest.raises(ValueError, match="exhausted"):
        check_coverage(np.ones(12), Case("tiny", 4, 2))


def test_shard_validation_rejects_duplicates_and_missing_decisions(tmp_path):
    """Duplicate coordinates cannot conceal missing reference trajectories."""
    path = tmp_path / "trace.npz"
    expected = np.full((4, 1), 1 << 40, dtype=np.uint64)
    rows = np.zeros((1, 2, 7), np.uint8)
    rows[:, :, 0] = 1
    np.savez(path, trace=rows, ids=[[2, 3]], steps=[[0, 0]])
    assert validate_trace(path, expected, 2, 2, 2, None) == 2
    np.savez(path, trace=rows, ids=[[2, 2]], steps=[[0, 0]])
    with pytest.raises(ValueError, match="duplicate"):
        validate_trace(path, expected, 2, 2, 2, None)
    rows[0, 1, 0] = 0
    np.savez(path, trace=rows, ids=[[2, 3]], steps=[[0, 0]])
    with pytest.raises(ValueError, match="Incomplete"):
        validate_trace(path, expected, 2, 2, 2, None)


def _fake_refill(options, bank, count, seed, runner_factory):
    """Exercise real barriers and emit overlapping worker intervals."""
    options.start_barrier.wait(timeout=3)
    options.start_barrier.wait(timeout=3)
    start = options.game_start
    trace = np.zeros((1, 2, 7), np.uint8)
    trace[:, :, 0] = 1
    np.savez(options.output / "refill-trace.npz", trace=trace,
             ids=[[start, start + 1]], steps=[[0, 0]])
    row = dict(complete=True, parity_leaves=3, pooled={"decisions": 2}, cache=True,
               timed_start=10 + start, timed_end=14 + start, lane_slots=2, replayed=0)
    (options.output / "summary.json").write_text(json.dumps(row))


def test_wall_time_shared_between_workers(monkeypatch, tmp_path):
    """Use the union span of the two jobs including the final straggler."""
    monkeypatch.setattr(worker, "collect_refill", _fake_refill)
    monkeypatch.setattr(worker, "GAMES", 4)
    monkeypatch.setattr(worker, "DECISIONS", 4)
    session = SimpleNamespace(options=SimpleNamespace(output=tmp_path),
                              compiler=SimpleNamespace(events={}), output_tree=SimpleNamespace(num_leaves=3))
    monitor = SimpleNamespace(checkpoint=lambda *args, **kwargs: None)
    trial = worker.Window(session, monitor, Case("tiny", 2, 2), "complete")
    result = trial.measure(None, np.full((4, 1), 1 << 40, np.uint64), 904200)
    assert result["timed_seconds"] == 6
    assert result["decisions_per_second"] == 4 / 6
