"""Bounded, ordered per-lane event blocks for non-switch mechanics."""
import os

import jax.numpy as jnp

from ninjax.records.events import EventBuffer, GatedEvents, RECORD_EVENTS, STORAGE_COLUMNS


# Explicit zero retains the historical full-history paths for comparisons.
COTTON = RECORD_EVENTS and os.environ.get("NINJAX_BENCH_PENDING_COTTON", "1") == "1"
CONTACT = RECORD_EVENTS and os.environ.get("NINJAX_BENCH_PENDING_CONTACT", "0") == "1"


def empty_pending(size):
    """Allocate an ordered block with data [size, columns] and scalar counters."""
    zeros = jnp.zeros(size, jnp.int32)
    return EventBuffer(jnp.zeros((size, STORAGE_COLUMNS), jnp.int32),
                       jnp.zeros(size, jnp.float32), jnp.int32(0), jnp.bool_(False),
                       zeros, zeros)


def commit_pending(history, pending, *following):
    """Append valid prefixes from one or more ordered, non-switch blocks.

    Each block has its own static row capacity. Only accepted counts advance
    the shared destination cursor. Dropped indices stay distinct even when
    the sum of block capacities exceeds the history capacity.
    """
    capacity = history.data.shape[0]
    blocks = (pending, *following)
    end = history.count
    overflow = history.overflow
    drop = capacity
    destinations = []
    for block in blocks:
        count = block.count
        failed = block.overflow
        if isinstance(history, GatedEvents):
            count = jnp.where(history.enabled, count, 0)
            failed = history.enabled & failed
        offsets = jnp.arange(block.data.shape[0], dtype=jnp.int32)
        dest = end + offsets
        destinations.append(jnp.where((offsets < count) & (dest < capacity), dest, drop + offsets))
        drop += block.data.shape[0]
        end = end + count
        overflow = overflow | failed

    indices = jnp.concatenate(destinations)
    updates = {}
    # These mechanics never write switch destinations. Preserve even stale slots.
    for name in ('data', 'hp_fraction_change', 'apparent_slot'):
        rows = jnp.concatenate([getattr(block, name) for block in blocks])
        updates[name] = getattr(history, name).at[indices].set(rows, mode="drop", unique_indices=True)
    return history.replace(**updates, count=jnp.minimum(end, capacity),
                           overflow=overflow | (end > capacity))
