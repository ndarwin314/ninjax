"""Exercise event study accounting across terminal lanes and cohort boundaries."""
from collections import Counter
import json
from types import SimpleNamespace

import numpy as np
import pytest

from ninjax.battle.types import Phase
from tools import event_rollout as rollout


def test_histograms():
    """Retired lanes retain old rows and must be excluded."""
    counts = {name: Counter() for name in rollout.POLICIES}
    batches = []
    rollout.record(counts, batches, np.arange(5), np.array([128, 16, 48, 49, 65]),
                   np.array([False, True, True, True, True]))
    assert batches == [[4, 3, 3, 3, 3, 2, 1]]
    assert not counts['uniform']
    assert counts['mixed'] == {65: 1}


class FakeAction:
    """Supply deterministic actions for the host orchestration test."""

    transformation = np.zeros((3, 2), np.int32)

    def encode(self):
        """Return both players' attack columns."""
        return self.transformation


def test_collect(tmp_path, monkeypatch):
    """Finish partial cohorts, retain trajectories and stop on overflow."""
    options = SimpleNamespace(output=tmp_path, width=3, target=6)
    monkeypatch.setattr(rollout, 'gather_teams', lambda bank, ids: ids)
    monkeypatch.setattr(rollout, 'initialize', lambda teams, ids, seed: (0, None, None))
    monkeypatch.setattr(rollout, 'select', lambda *args: FakeAction())
    monkeypatch.setattr(rollout, 'check_first', lambda *args: 401)
    overflow = np.zeros(3, bool)

    def step(state, action):
        """Only the first lane needs a second decision."""
        done = np.array([bool(state), True, True])
        events = SimpleNamespace(count=np.array([3, 4, 5]), overflow=overflow)
        after = SimpleNamespace(phase=np.where(done, Phase.TERMINAL, Phase.TURN),
                                battle=SimpleNamespace(events=events))
        timestep = SimpleNamespace(extras=dict(legal_action_mask=None, tera_action_mask=None))
        return after, timestep, np.ones(3, bool)

    monkeypatch.setattr(rollout, 'compile_runner', lambda *args: step)
    rollout.collect(options, None, 4, 42)
    report = json.loads((tmp_path / 'summary.json').read_text())
    assert report['pooled']['decisions'] == 6 and report['games'] == 4
    assert np.load(tmp_path / 'games-3.npz')['trace'][:, :, 0].sum() == 2
    overflow[0] = True
    monkeypatch.setattr(rollout, "CAPACITY", 128)
    with pytest.raises(RuntimeError, match='overflow'):
        rollout.collect(options, None, 4, 42)
    assert (tmp_path / 'failure.npz').exists()
    monkeypatch.setattr(rollout, "CAPACITY", 32)

    def replay(state, action, after, timestep, indices, path):
        """Correct the terminal flag and report an unclipped event count."""
        np.testing.assert_array_equal(indices, [0])
        after.phase[0] = Phase.TERMINAL
        return after, timestep, np.array([43])

    monkeypatch.setattr(rollout, 'recover', replay)
    options.target = 3
    rollout.collect(options, None, 3, 42)
    summary = json.loads((tmp_path / 'summary.json').read_text())
    assert summary['replayed'] == summary['replay_batches'] == 1
    assert summary['pooled']['decisions'] == 3
    assert summary['pooled']['maximum'] == 43
    assert summary['pooled']['exceeding']['32'] == 1
