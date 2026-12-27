"""Experimental grouped append for staged condition-event benchmarks."""
from contextlib import contextmanager
from unittest.mock import patch

import jax
import jax.numpy as jnp

from ninjax.battle import scheduler, terastallization
from tools import benchmark_staged_step as bench
from tools import staged_rare_gates as rare
from ninjax.records.events import (
    CAPACITY,
    EventKind,
    _HAZARDS,
    _SIDE_CONDITIONS,
    _event_data,
    _event_slots,
    condition_values,
)


def _append_changed_rows(events, rows, apparent, changed):
    """Append selected rows in order and mark overflow without overwriting rows."""
    # The small prefix sum lowers to elementwise adds and slices under vmap.
    ranks = jax.lax.associative_scan(jnp.add, changed.astype(jnp.int32))
    count = events.count + ranks[-1]
    destinations = events.count + ranks - 1
    fits = changed & (destinations < CAPACITY)
    # Distinct out-of-range indices let the scatter drop unused rows.
    indices = jnp.where(fits, destinations, CAPACITY + jnp.arange(changed.size, dtype=jnp.int32))
    return events.replace(
        data=events.data.at[indices].set(rows, mode='drop', unique_indices=True),
        hp_fraction_change=events.hp_fraction_change.at[indices].set(0., mode='drop', unique_indices=True),
        apparent_slot=events.apparent_slot.at[indices].set(apparent, mode='drop', unique_indices=True),
        count=jnp.minimum(count, CAPACITY),
        overflow=events.overflow | (count > CAPACITY),
    )



def capture_conditions_from_values(old, after):
    """Record changed field and side conditions in one ordered append."""
    events = _append_condition_changes(after.events, after.active_index, after.illusion_slot,
                                       after.event_context, old, condition_values(after))
    return after.replace(events=events)


@jax.jit
def _append_condition_changes(events, active_index, illusion_slot, context, before, after):
    """Build condition rows and append only changes in field and side order."""
    # Detail IDs 0–7 cover hazards and side conditions. IDs 8–11 cover
    # Perish Song, Flash Fire, Trick Room and Gravity in that order.
    sides = len(_HAZARDS) + len(_SIDE_CONDITIONS) + 2
    kinds = jnp.array([EventKind.WEATHER, EventKind.TERRAIN] + [EventKind.CONDITION] * (sides * 2 + 2))
    targets = jnp.array([-1, -1] + [0, 1] * sides + [-1, -1])
    details = jnp.array([0, 0] + [detail for detail in range(sides) for _ in range(2)] + [10, 11])
    slots, apparent = _event_slots(active_index, illusion_slot, targets)
    rows = _event_data(kinds, context.source, targets, slots, details,
                       context.cause, context.move_id, before, after, 0)
    return _append_changed_rows(events, rows, apparent, before != after)


@contextmanager
def grouped_conditions():
    """Patch the original and cloned scheduler callbacks only during lowering."""
    append = capture_conditions_from_values
    with (patch.object(scheduler, "capture_conditions_from_values", append),
          patch.object(terastallization, "capture_conditions_from_values", append),
          patch.dict(bench.complete_queued.__globals__, capture_conditions_from_values=append),
          patch.dict(rare._FAST_FINISH_TURN.__globals__, capture_conditions_from_values=append)):
        yield
