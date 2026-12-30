"""Check event diagnostics and the grouped recording candidate."""
import jax
import jax.numpy as jnp
import numpy as np
import pytest

from ninjax.records import events
from tools import benchmark_staged_step as bench
from tools.staged import staged_condition_event_candidate as grouped
from unit_tests.battle.test_battle import neutral_type


def test_grouped_conditions_preserve_order_and_overflow(neutral_type):
    """Multiple changed conditions must preserve the last available row."""
    _, state = neutral_type
    before = events.condition_values(state) + 1
    for count in (0, events.CAPACITY - 1):
        after = state.replace(events=state.events.replace(count=jnp.int32(count)))
        expected = events.capture_conditions_from_values(before, after)
        actual = grouped.capture_conditions_from_values(before, after)
        bench.check_reference(actual.events, bench.to_host(expected.events))


def test_project_both_views_and_overflow(monkeypatch):
    """Clip only the row dimension and detect a corrupted retained event."""
    monkeypatch.setattr(bench, 'CAPACITY', 16)
    full = events.EventBuffer.empty().replace(count=jnp.int32(17))
    views = jax.tree.map(lambda x: np.broadcast_to(x, (3, 2, *x.shape)), full.unpack())
    projected = bench._project_events(views)
    assert projected.kind.shape == (3, 2, 16)
    assert projected.overflow.all() and (projected.count == 16).all()
    with pytest.raises(AssertionError):
        bench.check_reference(projected.replace(kind=projected.kind + 1), projected)


def test_grouped_hooks_restore_reference():
    """Limit the candidate to lowering, including cloned callback namespaces."""
    original = bench.complete_queued.__globals__['capture_conditions_from_values']
    with grouped.grouped_conditions():
        assert bench.complete_queued.__globals__['capture_conditions_from_values'] is grouped.capture_conditions_from_values
    assert bench.complete_queued.__globals__['capture_conditions_from_values'] is original


def test_packed_metadata_range_and_host_decode(monkeypatch):
    """Keep enum bounds, identity sentinels and signed payloads lossless."""
    assert all(0 <= int(kind) < 32 for kind in events.EventKind)
    assert all(0 <= int(cause) < 32 for cause in events.Cause)
    fields = (max(events.EventKind), jnp.array([-1, 0, 1]), jnp.array([1, -1, 0]),
              jnp.array([5, 0, -1]), 999, max(events.Cause), 900, -90000, 90000, -12345)
    monkeypatch.setattr(events, "PACKED_EVENTS", False)
    original = events._event_data(*fields)
    monkeypatch.setattr(events, "PACKED_EVENTS", True)
    packed = events._event_data(*fields)
    assert packed.shape == (3, 6)
    np.testing.assert_array_equal(events.unpack_data(packed), original)
