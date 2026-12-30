"""Bounded, ordered per-lane event blocks for battle mechanics."""
from functools import partial
import os

from jax import lax
import jax.numpy as jnp

from ninjax.records.events import EventBuffer, EventKind, GatedEvents, MoveAnnouncements, RECORD_EVENTS, STORAGE_COLUMNS


# Explicit zero retains the historical full-history paths for comparisons.
COTTON = RECORD_EVENTS and os.environ.get("NINJAX_BENCH_PENDING_COTTON", "1") == "1"
CONTACT = RECORD_EVENTS and os.environ.get("NINJAX_BENCH_PENDING_CONTACT", "0") == "1"


def empty_pending(size, *, track_moves=False):
    """Allocate a block. Enable tracking only for callbacks that can emit MOVE."""
    zeros = jnp.zeros(size, jnp.int32)
    return EventBuffer(jnp.zeros((size, STORAGE_COLUMNS), jnp.int32),
                       jnp.zeros(size, jnp.float32), jnp.int32(0), jnp.bool_(False),
                       zeros, zeros, announcements=MoveAnnouncements.empty(size) if track_moves else None)


def _append_pending_move(index, summary, *, block, start, limit):
    """Rebase one pending MOVE row if it fits in the committed prefix."""
    position = block.positions[index]
    return summary.append(block.ids[index], position + (start << 4), (position >> 4) < limit)


def commit_pending(history, pending, *following, include_switches=False):
    """Append ordered prefixes, including apparent destinations when requested.

    Each block has its own static row capacity. Only accepted counts advance
    the shared destination cursor. Dropped indices stay distinct even when
    the sum of block capacities exceeds the history capacity. When
    include_switches is set, every SWITCH row must carry its apparent destination.
    """
    capacity = history.data.shape[0]
    blocks = (pending, *following)
    end = history.count
    overflow = history.overflow
    drop = capacity
    destinations = []
    announcements = history.announcements
    for block in blocks:
        count = block.count
        failed = block.overflow
        if isinstance(history, GatedEvents):
            count = jnp.where(history.enabled, count, 0)
            failed = history.enabled & failed
        if announcements is not None and block.announcements is not None:
            limit = jnp.minimum(count, capacity - end)
            append = partial(_append_pending_move, block=block.announcements, start=end, limit=limit)
            announcements = lax.fori_loop(0, block.announcements.count, append, announcements)
        offsets = jnp.arange(block.data.shape[0], dtype=jnp.int32)
        dest = end + offsets
        destinations.append(jnp.where((offsets < count) & (dest < capacity), dest, drop + offsets))
        drop += block.data.shape[0]
        end = end + count
        overflow = overflow | failed

    indices = jnp.concatenate(destinations)
    updates = {}
    # Ordinary event columns do not touch the apparent switch destination.
    for name in ('data', 'hp_fraction_change', 'apparent_slot'):
        rows = jnp.concatenate([getattr(block, name) for block in blocks])
        updates[name] = getattr(history, name).at[indices].set(rows, mode="drop", unique_indices=True)
    if include_switches:
        # Non-switch rows never modify this column, even at recycled indices.
        switches = jnp.concatenate([block.kind == EventKind.SWITCH for block in blocks])
        switch_indices = jnp.where(switches, indices, drop + jnp.arange(indices.size))
        rows = jnp.concatenate([block.apparent_switch_to for block in blocks])
        updates['apparent_switch_to'] = history.apparent_switch_to.at[switch_indices].set(
            rows, mode="drop", unique_indices=True)
    return history.replace(**updates, announcements=announcements, count=jnp.minimum(end, capacity),
                           overflow=overflow | (end > capacity))
