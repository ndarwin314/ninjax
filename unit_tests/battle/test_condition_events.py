"""Condition event batching preserves ordered rows and buffer boundaries."""
import jax
import jax.numpy as jnp
import numpy as np
import pytest

from ninjax.records.events import (
    CAPACITY,
    Cause,
    EventKind,
    capture_conditions_from_values,
    condition_values,
)
from unit_tests.battle.test_battle import neutral_type


def _sequential_events(state, old):
    """Build the expected condition rows in their public recording order."""
    events = state.events
    data = np.array(events.data)
    fractions = np.array(events.hp_fraction_change)
    apparent_slots = np.array(events.apparent_slot)
    apparent_switches = np.array(events.apparent_switch_to)
    count = int(events.count)
    overflow = bool(events.overflow)
    current = np.asarray(condition_values(state))
    targets = [-1, -1] + [player for _ in range(10) for player in (0, 1)] + [-1, -1]
    details = [0, 0] + [detail for detail in range(10) for _ in (0, 1)] + [10, 11]
    kinds = [EventKind.WEATHER, EventKind.TERRAIN] + [EventKind.CONDITION] * 22
    active = np.asarray(state.active_index)[:, 0]
    illusion = np.asarray(state.illusion_slot)
    for previous, value, target, detail, kind in zip(old, current, targets, details, kinds, strict=True):
        if previous == value:
            continue
        if count == CAPACITY:
            overflow = True
            continue
        slot = active[target] if target >= 0 else -1
        apparent = illusion[target] if target >= 0 and illusion[target] >= 0 else slot
        data[count] = [1, kind, int(state.event_context.source), target, slot, detail,
                       int(state.event_context.cause), int(state.event_context.move_id), previous, value, 0]
        fractions[count] = 0
        apparent_slots[count] = apparent
        count += 1
    return data, fractions, np.int32(count), np.bool_(overflow), apparent_slots, apparent_switches


@pytest.mark.parametrize(
    'count,already_overflow,changed',
    [
        (3, False, ()),
        (3, False, (0, 1, 2, 5, 20, 22, 23)),
        (0, False, tuple(range(24))),
        (CAPACITY - 3, False, (0, 1, 2)),
        (CAPACITY - 2, False, (0, 2, 3, 23)),
        (CAPACITY, False, ()),
        (CAPACITY, False, (3,)),
        (CAPACITY, True, ()),
    ],
)
def test_condition_events_preserve_order_and_buffer(neutral_type, count, already_overflow, changed):
    """Condition changes append in order and retain prior and unused buffer rows."""
    _, state = neutral_type
    events = state.events.replace(
        data=jnp.arange(CAPACITY * 11, dtype=jnp.int32).reshape(CAPACITY, 11),
        hp_fraction_change=jnp.arange(CAPACITY, dtype=jnp.float32) / 100,
        apparent_slot=jnp.arange(CAPACITY, dtype=jnp.int32) + 200,
        apparent_switch_to=jnp.arange(CAPACITY, dtype=jnp.int32) + 500,
        count=jnp.int32(count),
        overflow=jnp.bool_(already_overflow),
    )
    state = state.replace(
        events=events,
        active_index=jnp.array([[2], [4]], dtype=jnp.int32),
        illusion_slot=jnp.array([5, -1], dtype=jnp.int32),
        event_context=state.event_context.replace(
            source=jnp.int32(1), cause=jnp.int32(Cause.MOVE), move_id=jnp.int32(123)),
    )
    old = condition_values(state).at[jnp.asarray(changed, dtype=jnp.int32)].add(-7)
    expected = _sequential_events(state, np.asarray(old))
    result = jax.jit(capture_conditions_from_values)(old, state)
    for actual, reference in zip(jax.tree.leaves(result.events), expected, strict=True):
        np.testing.assert_array_equal(actual, reference)
