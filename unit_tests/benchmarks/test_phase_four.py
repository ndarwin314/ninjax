"""Verify Phase 4 configuration and lane-independent comparison."""
from types import SimpleNamespace

import numpy as np

from tools import phase_four as phase


def test_plan(tmp_path):
    """Use one timing window, fresh output paths and the same game bank."""
    options = SimpleNamespace(output=tmp_path, bank=tmp_path / 'bank', reference=tmp_path / 'reference',
                              memory_fraction=.90, backend='gpu', rss_limit_mib=0)
    cases = phase.plan(options)
    assert len(cases) == len({c['report'] for c in cases}) == 12
    for case in cases:
        env = case['environment']
        assert env['NINJAX_BENCH_EVENT_CAPACITY'] == '32'
        assert env['NINJAX_BENCH_PACKED_EVENTS'] == '1'
        assert env['JAX_ENABLE_COMPILATION_CACHE'] == 'false'
        cmd = case['command']
        if case['kind'] == 'profile':
            assert cmd[cmd.index('--timing-repeats') + 1] == '1'
            assert '--load-reference' in cmd
        if case['kind'] == 'rollout':
            assert cmd[cmd.index('--games') + 1] == str(phase.GAMES)


def test_reordered_refill(tmp_path):
    """Compare a recycled lane and detect one changed transformation."""
    fixed = tmp_path / 'fixed'
    refill = tmp_path / 'refill'
    fixed.mkdir()
    refill.mkdir()
    trace = np.zeros((2, 3, 7), np.uint8)
    trace[0, :, 0] = 1
    trace[1, 1, 0] = 1
    trace[0, :, 1] = [3, 5, 9]
    np.savez(fixed / 'games-0.npz', ids=np.arange(3), trace=trace)
    reference = phase.trajectory_table(fixed, 3)
    rows = trace[:, :2].copy()
    rows[1, 0] = trace[0, 2]
    for changes in (0, 1):
        rows[1, 0, 6] = changes * 4
        np.savez(refill / 'refill-trace.npz', ids=[[0, 1], [2, 1]], steps=[[0, 0], [0, 1]], trace=rows)
        assert phase.compare(reference, phase.trajectory_table(refill, 3)) == (changes, changes)
