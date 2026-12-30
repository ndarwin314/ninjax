"""Verify replay projects complete events into each primary capacity."""
import dataclasses

import numpy as np
import pytest

from ninjax.records.events import EventBuffer, TransitionEvents
from tools import event_recovery


@dataclasses.dataclass(frozen=True)
class Container:
    """Small stand-in for the nested immutable state and timestep records."""
    battle: object = None
    transition_events: object = None
    events: object = None
    observation: object = None
    transitions: object = None

    @property
    def event_history(self):
        """Read the transition writer from its outer owner."""
        return self.transition_events

    def with_transition_events(self, events):
        """Replace the outer transition writer."""
        return self.replace(transition_events=events)

    def replace(self, **updates):
        """Return a copy with the requested fields replaced."""
        return dataclasses.replace(self, **updates)


@pytest.mark.parametrize('capacity', [24, 32])
@pytest.mark.parametrize('count', [23, 24, 25, 32, 33, 43])
def test_replay_projection_preserves_order_and_overflow(monkeypatch, capacity, count):
    """Keep each event field and the two public views in their original order."""
    monkeypatch.setattr(event_recovery, 'CAPACITY', capacity)
    rows = np.arange(128, dtype=np.int32)
    events = EventBuffer(data=np.tile(rows[:, None], (1, 6)),
                         hp_fraction_change=rows.astype(np.float32),
                         count=np.int32(count), overflow=np.bool_(False),
                         apparent_slot=rows + 100, apparent_switch_to=rows + 200)
    fields = {name: np.tile(rows, (2, 1)) + offset * 1000
              for offset, name in enumerate(TransitionEvents.__dataclass_fields__)
              if name not in ('count', 'overflow')}
    transitions = TransitionEvents(**fields, count=np.array([count, count], np.int32),
                                   overflow=np.array([False, False]))
    state = Container(transition_events=events)
    timestep = Container(observation=Container(transitions=transitions))

    state, timestep = event_recovery._prefix(state, timestep)
    result = state.event_history
    assert int(result.count) == min(count, capacity)
    assert bool(result.overflow) == (count > capacity)
    np.testing.assert_array_equal(result.data[:, 0], rows[:capacity])
    np.testing.assert_array_equal(result.apparent_slot, (rows + 100)[:capacity])
    np.testing.assert_array_equal(result.apparent_switch_to, (rows + 200)[:capacity])
    np.testing.assert_array_equal(result.hp_fraction_change, rows[:capacity])
    result = timestep.observation.transitions
    np.testing.assert_array_equal(result.count, [min(count, capacity)] * 2)
    np.testing.assert_array_equal(result.overflow, [count > capacity] * 2)
    for name, value in fields.items():
        np.testing.assert_array_equal(getattr(result, name), value[:, :capacity])
