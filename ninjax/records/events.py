"""Fixed-capacity, ordered transition events; no Python containers grow while tracing."""
from functools import partial
from enum import IntEnum
import os

import numpy as np

import jax
import jax.numpy as jnp
from flax import struct


# Diagnostic-only process setting, fixed before JAX traces or fixtures are built.
# Zero retains the normal layout while suppressing every event producer.
_BENCH_CAPACITY = int(os.environ.get("NINJAX_BENCH_EVENT_CAPACITY", "128"))
if _BENCH_CAPACITY not in (0, 16, 24, 32, 40, 48, 64, 128):
    raise ValueError("NINJAX_BENCH_EVENT_CAPACITY must be 0, 16, 24, 32, 40, 48, 64, or 128")
RECORD_EVENTS = _BENCH_CAPACITY != 0
CAPACITY = _BENCH_CAPACITY or 128
PACKED_EVENTS = os.environ.get("NINJAX_BENCH_PACKED_EVENTS", "0") == "1"
STORAGE_COLUMNS = 6 if PACKED_EVENTS else 11

class EventKind(IntEnum):
    """Eventkind."""
    HP = 1
    STATUS = 2
    BOOST = 3
    SWITCH = 4
    WEATHER = 5
    TERRAIN = 6
    CONDITION = 7
    MOVE = 8
    MISS = 9
    IMMUNE = 10
    FAINT = 11
    INTERRUPTED = 12
    CRITICAL = 13
    ITEM = 14
    ABILITY = 15
    ITEM_REVEALED = 16
    MOVE_FAILED = 17
    TYPE = 18
    FORM = 19
    MOVE_COPY = 20

class Cause(IntEnum):
    """Cause."""
    OTHER = 0
    MOVE = 1
    INDIRECT = 2
    SWITCH = 3
    FIELD = 4
    RECOIL = 5
    CONTACT = 6
    WEATHER = 7
    TERRAIN = 8
    STATUS = 9
    PERISH = 10
    CONFUSION = 11
    DESTINY_BOND = 12
    SELF_KO = 13

@struct.dataclass
class TransitionEvents:
    """Fixed-capacity public event arrays with valid-entry and overflow tracking."""
    valid: jax.Array
    kind: jax.Array
    source: jax.Array
    target: jax.Array
    slot: jax.Array
    detail: jax.Array
    cause: jax.Array
    move: jax.Array
    before: jax.Array
    after: jax.Array
    hp_change: jax.Array
    hp_fraction_change: jax.Array
    count: jax.Array
    overflow: jax.Array

    @classmethod
    def empty(cls):
        """Empty."""
        return cls(valid=jnp.zeros(CAPACITY, bool),
                   **{name: jnp.zeros(CAPACITY, jnp.int32) for name in
                      ('kind', 'source', 'target', 'slot', 'detail', 'cause', 'move', 'before', 'after', 'hp_change')},
                   hp_fraction_change=jnp.zeros(CAPACITY, jnp.float32),
                   count=jnp.int32(0), overflow=jnp.bool_(False))


INT_FIELDS = ('valid', 'kind', 'source', 'target', 'slot', 'detail', 'cause', 'move', 'before', 'after', 'hp_change')


def _metadata_field(metadata, name, *, where=jnp.where):
    """Decode enum and signed identity fields from packed metadata."""
    shift, bits, signed = {"valid": (0, 1, False), "kind": (1, 5, False),
                           "source": (6, 2, True), "target": (8, 2, True),
                           "slot": (10, 4, True), "cause": (14, 5, False)}[name]
    value = (metadata >> shift) & ((1 << bits) - 1)
    return where(value >= (1 << (bits - 1)), value - (1 << bits), value) if signed else value


def unpack_data(data):
    """Expand host packed rows to canonical int32 columns for parity checks."""
    data = np.asarray(data)
    if data.shape[-1] == len(INT_FIELDS):
        return data
    if data.shape[-1] != 6:
        raise ValueError("Unexpected event data layout")
    metadata = data[..., 0]
    identities = [_metadata_field(metadata, name, where=np.where) for name in INT_FIELDS[:5]]
    cause = _metadata_field(metadata, "cause", where=np.where)
    return np.stack((*identities, data[..., 1], cause, data[..., 2], data[..., 3],
                     data[..., 4], data[..., 5]), axis=-1).astype(np.int32)


@struct.dataclass
class MoveAnnouncements:
    """Sparse MOVE index. Positions encode event row, source and actual slot."""

    ids: jax.Array
    positions: jax.Array
    count: jax.Array

    @classmethod
    def empty(cls, capacity):
        """Initialize one index slot per possible stored announcement."""
        zeros = jnp.zeros(capacity, jnp.int32)
        return cls(zeros, zeros, jnp.int32(0))

    def append(self, detail, position, enabled):
        """Append a stored announcement; skip rows without a public move."""
        index = jnp.where(enabled, self.count, self.ids.shape[0])
        return self.replace(ids=self.ids.at[index].set(detail, mode='drop'),
                            positions=self.positions.at[index].set(position, mode='drop'),
                            count=self.count + enabled.astype(jnp.int32))


def resize_move_announcements(summary, capacity):
    """Resize a scalar or batched host index to match projected event rows."""
    if summary is None:
        return None
    positions = np.asarray(summary.positions)
    ids = np.asarray(summary.ids)
    size = positions.shape[-1]
    retained = (np.arange(size) < np.asarray(summary.count)[..., None]) & ((positions >> 4) < capacity)
    padding = ((0, 0),) * (positions.ndim - 1) + ((0, max(0, capacity - size)),)
    return MoveAnnouncements(
        np.pad(np.where(retained, ids, 0), padding)[..., :capacity],
        np.pad(np.where(retained, positions, 0), padding)[..., :capacity],
        np.sum(retained, axis=-1, dtype=np.int32))


def _same_announcement(index, found, *, summary, cursor, identity, ids):
    """Check one sparse entry against the actor and requested move IDs."""
    position = summary.positions[index]
    matches = ((position >> 4) >= cursor) & ((position & 15) == identity)
    return found | (matches & (summary.ids[index] == ids))


@struct.dataclass
class EventBuffer:
    """Compact ordered event rows with a fixed capacity and overflow tracking."""
    data: jax.Array
    hp_fraction_change: jax.Array
    count: jax.Array
    overflow: jax.Array
    # Opponent-visible identity at the instant each event was emitted.
    apparent_slot: jax.Array
    apparent_switch_to: jax.Array
    announcements: MoveAnnouncements | None = struct.field(default=None, kw_only=True)

    @classmethod
    def empty(cls):
        """Empty."""
        return cls(jnp.zeros((CAPACITY, STORAGE_COLUMNS), jnp.int32),
                   jnp.zeros(CAPACITY, jnp.float32), jnp.int32(0), jnp.bool_(False),
                   jnp.zeros(CAPACITY, jnp.int32), jnp.zeros(CAPACITY, jnp.int32),
                   announcements=MoveAnnouncements.empty(CAPACITY))

    def with_move_announcements(self):
        """Index a legacy scalar buffer when entering the public step."""
        if self.announcements is not None:
            return self
        capacity = self.data.shape[0]
        rows = jnp.arange(capacity, dtype=jnp.int32)
        source, slot = self.source, self.slot
        eligible = (self.valid & (rows < self.count) & (self.kind == EventKind.MOVE) &
                    (source >= 0) & (source < 2) & (slot >= 0) & (slot < 6))
        indices = jnp.nonzero(eligible, size=capacity, fill_value=0)[0].astype(jnp.int32)
        count = jnp.count_nonzero(eligible).astype(jnp.int32)
        valid = rows < count
        positions = (indices << 4) | (source[indices] << 3) | slot[indices]
        return self.replace(announcements=MoveAnnouncements(
            jnp.where(valid, self.detail[indices], 0), jnp.where(valid, positions, 0), count))

    def announced_moves(self, cursor, source, slot, ids):
        """Match stored announcements without traversing HP and condition rows."""
        summary = self.with_move_announcements().announcements
        step = partial(_same_announcement, summary=summary, cursor=cursor, identity=source * 8 + slot, ids=ids)
        return jax.lax.fori_loop(0, summary.count, step, jnp.zeros_like(ids, dtype=bool))

    def unpack(self):
        """Unpack."""
        return TransitionEvents(**{name: getattr(self, name) for name in INT_FIELDS},
            hp_fraction_change=self.hp_fraction_change, count=self.count, overflow=self.overflow)

    @property
    def valid(self):
        """Return the valid event field."""
        return (_metadata_field(self.data[..., 0], "valid") if PACKED_EVENTS else self.data[..., 0]).astype(bool)

    @property
    def kind(self):
        """Return the kind event field."""
        return (_metadata_field(self.data[..., 0], "kind") if PACKED_EVENTS else self.data[..., 1])

    @property
    def source(self):
        """Return the source event field."""
        return (_metadata_field(self.data[..., 0], "source") if PACKED_EVENTS else self.data[..., 2])

    @property
    def target(self):
        """Return the target event field."""
        return (_metadata_field(self.data[..., 0], "target") if PACKED_EVENTS else self.data[..., 3])

    @property
    def slot(self):
        """Return the slot event field."""
        return (_metadata_field(self.data[..., 0], "slot") if PACKED_EVENTS else self.data[..., 4])

    @property
    def detail(self):
        """Return the detail event field."""
        return (self.data[..., 1] if PACKED_EVENTS else self.data[..., 5])

    @property
    def cause(self):
        """Return the cause event field."""
        return (_metadata_field(self.data[..., 0], "cause") if PACKED_EVENTS else self.data[..., 6])

    @property
    def move(self):
        """Return the move event field."""
        return (self.data[..., 2] if PACKED_EVENTS else self.data[..., 7])

    @property
    def before(self):
        """Return the before event field."""
        return (self.data[..., 3] if PACKED_EVENTS else self.data[..., 8])

    @property
    def after(self):
        """Return the after event field."""
        return (self.data[..., 4] if PACKED_EVENTS else self.data[..., 9])

    @property
    def hp_change(self):
        """Return the hp_change event field."""
        return (self.data[..., 5] if PACKED_EVENTS else self.data[..., 10])


@struct.dataclass
class GatedEvents(EventBuffer):
    """Internal writer with a scalar lane gate. Its payload has the public layout."""
    enabled: jax.Array

    def history(self):
        """Return the public history without the speculative write predicate."""
        return EventBuffer(self.data, self.hp_fraction_change, self.count, self.overflow,
                           self.apparent_slot, self.apparent_switch_to, announcements=self.announcements)


def gate_events(state, enabled):
    """Set the cumulative acceptance predicate before a speculative stage."""
    e = state.events
    return state.replace(events=GatedEvents(e.data, e.hp_fraction_change, e.count, e.overflow,
                                            e.apparent_slot, e.apparent_switch_to,
                                            jnp.asarray(enabled, bool).reshape(()), announcements=e.announcements))


def emit(state, kind, target=-1, detail=0, before=0, after=0,
         hp_change=0, hp_fraction_change=0., enabled=True, apparent_after=None):
    """Append only actual events. Overflow is explicit and never overwrites history."""
    events = _append_event(state.events, state.active_index, state.event_context.source,
                           state.event_context.cause, state.event_context.move_id, kind, target, detail,
                           before, after, hp_change, hp_fraction_change, enabled,
                           state.illusion_slot, apparent_after)
    return state.replace(events=events)


def _append_event(e, active_index, source, cause, move, kind, target, detail, before, after,
                  hp_change, hp_fraction_change, enabled, illusion_slot, apparent_after=None, *, track_moves=True):
    """Append one event using the buffer and the fields recorded in its rows."""
    if not RECORD_EVENTS:
        return e
    enabled = jnp.asarray(enabled).reshape(())
    if isinstance(e, GatedEvents):
        enabled &= e.enabled
    room = e.count < e.data.shape[0]
    target = jnp.asarray(target, jnp.int32).reshape(())
    slot, apparent = _event_slots(active_index, illusion_slot, target)
    row = _event_data(kind, source, target, slot, detail, cause, move, before, after, hp_change).reshape(STORAGE_COLUMNS)
    stored = enabled & room
    index = jnp.where(stored, e.count, e.data.shape[0])
    if track_moves and e.announcements is not None and (not isinstance(kind, int) or kind == EventKind.MOVE):
        if PACKED_EVENTS:
            recorded_kind = _metadata_field(row[0], 'kind')
            actor = _metadata_field(row[0], 'source')
            actual = _metadata_field(row[0], 'slot')
            recorded_id = row[1]
        else:
            recorded_kind, actor, actual, recorded_id = row[1], row[2], row[4], row[5]
        position = (e.count << 4) | (actor << 3) | actual
        keep = (stored & (recorded_kind == EventKind.MOVE) &
                (actor >= 0) & (actor < 2) & (actual >= 0) & (actual < 6))
        e = e.replace(announcements=e.announcements.append(recorded_id, position, keep))
    e = e.replace(data=e.data.at[index].set(row, mode='drop'),
                  hp_fraction_change=e.hp_fraction_change.at[index].set(jnp.asarray(hp_fraction_change, jnp.float32).reshape(()), mode='drop'),
                  count=e.count + (enabled & room).astype(jnp.int32),
                  apparent_slot=e.apparent_slot.at[index].set(apparent, mode='drop'))
    if apparent_after is not None:
        e = e.replace(apparent_switch_to=e.apparent_switch_to.at[index].set(apparent_after, mode='drop'))
    return e.replace(overflow=e.overflow | (enabled & ~room))


def _event_slots(active_index, illusion_slot, target):
    """Read the actual and opponent-visible slots for an event target."""
    index = jnp.maximum(target, 0)
    slot = jnp.where(target >= 0, active_index[index, 0], -1)
    apparent = jnp.where(target >= 0, illusion_slot[index], -1)
    return slot, jnp.where(apparent >= 0, apparent, slot)


def _event_data(kind, source, target, slot, detail, cause, move, before, after, hp_change):
    """Pack scalar or broadcastable vector fields in storage order."""
    values = dict(valid=True, kind=kind, source=source, target=target, slot=slot, detail=detail,
                  cause=cause, move=move, before=before, after=after, hp_change=hp_change)
    columns = jnp.broadcast_arrays(*(jnp.asarray(values[name], jnp.int32) for name in INT_FIELDS))
    if not PACKED_EVENTS:
        return jnp.stack(columns, axis=-1)
    valid, kind, source, target, slot, detail, cause, move, before, after, hp = columns
    metadata = (valid | (kind << 1) | ((source & 3) << 6) | ((target & 3) << 8)
                | ((slot & 15) << 10) | (cause << 14))
    return jnp.stack((metadata, detail, move, before, after, hp), axis=-1)


def emit_boost_changes(state, target, before, after):
    """Record changed stages in normal-stat then accuracy/evasion order."""
    if not RECORD_EVENTS:
        return state
    target = jnp.asarray(target, jnp.int32).reshape(())
    slot, apparent = _event_slots(state.active_index, state.illusion_slot, target)
    events = _append_boost_changes(state.events, state.event_context, target, slot, apparent, before, after)
    return state.replace(events=events)


@jax.jit
def _append_boost_changes(events, context, target, slot, apparent, before, after):
    """Compact ordered boost rows and append the ones that fit in the buffer."""
    stats = jnp.arange(before.size, dtype=jnp.int32)
    changed = before != after
    if isinstance(events, GatedEvents):
        changed &= events.enabled
    # The small prefix sum lowers to elementwise adds and slices under vmap.
    ranks = jax.lax.associative_scan(jnp.add, changed.astype(jnp.int32))
    count = events.count + ranks[-1]
    destinations = events.count + ranks - 1
    fits = changed & (destinations < events.data.shape[0])
    # Distinct out-of-range indices let the scatter drop unused rows.
    indices = jnp.where(fits, destinations, events.data.shape[0] + stats)
    rows = _event_data(EventKind.BOOST, context.source, target, slot, stats,
                       context.cause, context.move_id, before, after, 0)
    return events.replace(
        data=events.data.at[indices].set(rows, mode='drop', unique_indices=True),
        hp_fraction_change=events.hp_fraction_change.at[indices].set(0., mode='drop', unique_indices=True),
        apparent_slot=events.apparent_slot.at[indices].set(apparent, mode='drop', unique_indices=True),
        count=jnp.minimum(count, events.data.shape[0]),
        overflow=events.overflow | (count > events.data.shape[0]),
    )


_HAZARDS = ('stealth_rocks', 'sticky_webs', 'spikes', 'toxic_spikes')
_SIDE_CONDITIONS = ('reflect', 'light_screen', 'aurora_veil', 'tailwind')


def condition_values(state):
    """Read the field and side values used for scheduler condition events."""
    shared = jnp.array([state.weather.weather, state.terrain.terrain], jnp.int32)
    hazards = tuple(getattr(state.hazards, name)[:, 0] for name in _HAZARDS)
    sides = tuple(getattr(state.side_conditions, name)[:, 0] for name in _SIDE_CONDITIONS)
    endings = jnp.array([state.trick_room_duration, state.gravity_duration], jnp.int32)
    return jnp.concatenate((shared, *hazards, *sides, state.perish_turns[:, 0],
                            state.volatile_status.ability_state.flash_fire[:, 0], endings)).astype(jnp.int32)


def capture_conditions(before, after):
    """Record field and side changes from two battle states."""
    return capture_conditions_from_values(condition_values(before), after)


def capture_conditions_from_values(old, after):
    """Record condition changes in their existing field and side order."""
    if not RECORD_EVENTS:
        return after
    # Detail IDs 0–8 are side conditions, 9 is Flash Fire, and 10–11
    # are Trick Room and Gravity. Other volatile events are emitted elsewhere.
    sides = len(_HAZARDS) + len(_SIDE_CONDITIONS) + 2
    kinds = jnp.array([EventKind.WEATHER, EventKind.TERRAIN] + [EventKind.CONDITION] * (sides * 2 + 2))
    targets = jnp.array([-1, -1] + [0, 1] * sides + [-1, -1])
    details = jnp.array([0, 0] + [detail for detail in range(sides) for _ in range(2)] + [10, 11])
    record = partial(_record_condition, active_index=after.active_index, illusion_slot=after.illusion_slot, source=after.event_context.source,
                     cause=after.event_context.cause, move=after.event_context.move_id)
    events, _ = jax.lax.scan(record, after.events, (kinds, targets, details, old, condition_values(after)))
    return after.replace(events=events)


def _record_condition(events, row, *, active_index, illusion_slot, source, cause, move):
    """Append a changed condition without carrying the battle through the scan."""
    kind, target, detail, a, b = row
    return _append_event(events, active_index, source, cause, move, kind, target, detail,
                         a, b, 0, 0., a != b, illusion_slot, track_moves=False), None
