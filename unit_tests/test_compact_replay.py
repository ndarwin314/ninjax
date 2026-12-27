"""Regression checks for arbitrary-width staged replay configuration."""

import argparse
import sys
from types import SimpleNamespace

import numpy as np
import pytest

from tools import benchmark_compact_events as compact
from tools import benchmark_gate_matrix as matrix


@pytest.mark.parametrize('width', [1, 5, 9])
def test_compact_arguments_select_native_width(monkeypatch, width):
    """The chosen width determines both the vmap shape and archive paths."""
    monkeypatch.setattr(sys, 'argv', ['replay', 'replay', '--buffers', 'on', '--width', str(width),
                                      '--rss-limit-mib', '0'])
    args = compact.arguments()
    assert args.width == args.batch_size == width
    assert args.rss_limit_mib == 0
    assert args.label == f'on-{width}'
    assert args.archive == matrix.PREVIOUS / f'on-{width}' / 'stages'


def test_compact_default_preserves_width_eight(monkeypatch):
    """Existing width-eight commands retain their artifact layout."""
    monkeypatch.setattr(sys, 'argv', ['replay', 'replay', '--buffers', 'off'])
    assert compact.arguments().label == 'off-8'


@pytest.mark.parametrize('width', [0, -1])
def test_compact_rejects_invalid_width(monkeypatch, width):
    """A replay cannot compile an empty or negative batch."""
    monkeypatch.setattr(sys, 'argv', ['replay', 'replay', '--buffers', 'on', '--width', str(width)])
    with pytest.raises(SystemExit):
        compact.arguments()


@pytest.mark.parametrize('width', [1, 5, 9])
def test_conditions_cover_partial_cycle(monkeypatch, width):
    """Every lane is checked against its own cyclic condition action."""
    details = np.resize([detail for _, detail in compact.CONDITION_ACTIONS], width)
    events = SimpleNamespace(
        valid=np.ones((width, 3), dtype=bool),
        kind=np.tile([compact.EventKind.CONDITION, compact.EventKind.CONDITION, compact.EventKind.WEATHER], (width, 1)),
        detail=np.stack([details, np.full(width, 11), np.zeros(width)], axis=1),
        cause=np.tile([0, compact.Cause.FIELD, 0], (width, 1)),
        source=np.tile([0, 0, 1], (width, 1)),
        before=np.tile([0, 1, compact.WeatherEnum.NONE], (width, 1)),
        after=np.tile([0, 0, compact.WeatherEnum.RAIN], (width, 1)),
    )
    event_type = type('EventBufferStub', (), {'unpack': lambda value: value})
    event_object = event_type()
    episode = SimpleNamespace(battle=SimpleNamespace(events=event_object))
    episode_tree = SimpleNamespace(num_leaves=0, unflatten=lambda values: episode)
    output_tree = SimpleNamespace(children=lambda: (episode_tree,))
    monkeypatch.setattr(compact.jax, 'vmap', lambda function: lambda value: events)
    monkeypatch.setattr(compact.bench, 'to_host', lambda value: value)
    assert compact.check_conditions((), output_tree) == [1] * width
    events.detail[width - 1, 0] = 999
    with pytest.raises(AssertionError):
        compact.check_conditions((), output_tree)


@pytest.mark.parametrize('width', [1, 5, 9])
def test_replay_rejects_mismatched_cached_inputs(tmp_path, monkeypatch, width):
    """A stale serialized batch is rejected before any device load."""
    archive = tmp_path / 'replay-inputs.pickle'
    archive.touch()
    snapshot = {'mixed': [(np.zeros((width + 1, 2)), False)]}
    monkeypatch.setattr(compact.saved, 'read_pickle', lambda path: (snapshot, None, None))
    with pytest.raises(ValueError, match='expected width'):
        compact.replay_inputs(argparse.Namespace(width=width), archive, None, None)


def test_throughput_uses_actual_accepted_decisions():
    """Partial or terminal batches count accepted work, rather than scheduled lanes."""
    row = {'accepted': 5, 'runtime': {'control': {'decisions_per_second': 8.0}}}
    matrix.normalize_throughput(row)
    assert row['runtime']['control']['decisions_per_second'] == 10.0
