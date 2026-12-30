"""Exercise parity-screen orchestration using a lightweight deterministic runner."""
from collections import Counter
import json
import pickle

from flax import struct
import jax
import jax.numpy as jnp
import pytest

from tools import phase_six_c_replay as replay
from unit_tests.battle.test_battle import neutral_type


@struct.dataclass
class Episode:
    """Small episode with the battle fields required by the comparator."""
    battle: object
    key: object
    phase: object


class FakeCompiler:
    """Expose the compiler reports consumed by the replay summary."""
    def __init__(self):
        self.events = Counter()
        self.report = {}

    def close(self):
        """Finish the fake session."""


class FakeSession:
    """Return deterministic state, timestep and acceptance values."""
    changed = False

    def __init__(self, options, jax_module, compiler):
        self.options = options
        self.compile_seconds = 0

    def factory(self, state, action, report):
        """Accept the first snapshot."""

    def prepare(self, case):
        """Accept the A7 configuration."""

    def step(self, state, action, *, config):
        """Return one result for every selected lane."""
        width = state.phase.shape[0]
        return state, jnp.full(width, int(self.changed)), jnp.ones(width, bool)


def test_replay_detects_output_change(neutral_type, tmp_path, monkeypatch):
    """The candidate fails and records a changed output leaf."""
    _, battle = neutral_type
    state = Episode(battle, jax.random.key(7), jnp.int32(0))
    batch = jax.tree.map(lambda value: jnp.stack((jnp.asarray(value), jnp.asarray(value))), state)
    capture = tmp_path / 'capture' / 'batch-00000'
    capture.mkdir(parents=True)
    with (capture / 'parity-input.pickle').open('wb') as stream:
        pickle.dump((batch, jnp.zeros((2, 2), jnp.int32)), stream)
    monkeypatch.setattr(replay, 'require_gpu', lambda: None)
    monkeypatch.setattr(replay, 'Compiler', FakeCompiler)
    monkeypatch.setattr(replay, 'Session', FakeSession)
    monkeypatch.delenv('NINJAX_SHARED_MOVE_CATALOGUE', raising=False)
    baseline = tmp_path / 'control'
    replay.run(capture.parent, baseline, None, [0])
    matching = tmp_path / 'matching'
    replay.run(capture.parent, matching, baseline, [0])
    assert json.loads((matching / 'batch-00000' / 'parity.json').read_text())['differences'] == {
        'input': [], 'output': []}
    with monkeypatch.context() as candidate:
        candidate.setenv('NINJAX_SHARED_MOVE_CATALOGUE', '1')
        shared = tmp_path / 'catalogue'
        replay.run(capture.parent, shared, baseline, [0])
        summary = json.loads((shared / 'summary.json').read_text())
        assert summary['catalogue_fingerprint']
        assert summary['batches'][0]['differences'] == {'input': [], 'output': []}
    FakeSession.changed = True
    try:
        with pytest.raises(ValueError, match='parity failed'):
            replay.run(capture.parent, tmp_path / 'different', baseline, [0])
    finally:
        FakeSession.changed = False
    differences = json.loads((tmp_path / 'different' / 'batch-00000' / 'parity.json').read_text())
    assert differences['differences']['output']
