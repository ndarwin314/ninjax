"""Fixed-capacity, ordered transition events; no Python containers grow while tracing."""
from functools import partial
from enum import IntEnum

import jax
import jax.numpy as jnp
from flax import struct


CAPACITY = 128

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

    @classmethod
    def empty(cls):
        """Empty."""
        return cls(jnp.zeros((CAPACITY, len(INT_FIELDS)), jnp.int32),
                   jnp.zeros(CAPACITY, jnp.float32), jnp.int32(0), jnp.bool_(False),
                   jnp.zeros(CAPACITY, jnp.int32), jnp.zeros(CAPACITY, jnp.int32))

    def unpack(self):
        """Unpack."""
        return TransitionEvents(**{name: getattr(self, name) for name in INT_FIELDS},
            hp_fraction_change=self.hp_fraction_change, count=self.count, overflow=self.overflow)

    @property
    def valid(self):
        """Valid."""
        return self.data[..., 0].astype(bool)

    @property
    def kind(self):
        """Kind."""
        return self.data[..., 1]

    @property
    def source(self):
        """Source."""
        return self.data[..., 2]

    @property
    def target(self):
        """Target."""
        return self.data[..., 3]

    @property
    def slot(self):
        """Slot."""
        return self.data[..., 4]

    @property
    def detail(self):
        """Detail."""
        return self.data[..., 5]

    @property
    def cause(self):
        """Cause."""
        return self.data[..., 6]

    @property
    def move(self):
        """Move."""
        return self.data[..., 7]

    @property
    def before(self):
        """Before."""
        return self.data[..., 8]

    @property
    def after(self):
        """After."""
        return self.data[..., 9]

    @property
    def hp_change(self):
        """Hp change."""
        return self.data[..., 10]

def emit(state, kind, target=-1, detail=0, before=0, after=0,
         hp_change=0, hp_fraction_change=0., enabled=True, apparent_after=None):
    """Append only actual events. Overflow is explicit and never overwrites history."""
    events = _append_event(state.events, state.active_index, state.event_context.source,
                           state.event_context.cause, state.event_context.move_id, kind, target, detail,
                           before, after, hp_change, hp_fraction_change, enabled,
                           state.illusion_slot, apparent_after)
    return state.replace(events=events)


def _append_event(e, active_index, source, cause, move, kind, target, detail, before, after,
                  hp_change, hp_fraction_change, enabled, illusion_slot, apparent_after=None):
    """Append one event using the buffer and the fields recorded in its rows."""
    enabled = jnp.asarray(enabled).reshape(())
    room = e.count < CAPACITY
    target = jnp.asarray(target, jnp.int32).reshape(())
    slot, apparent = _event_slots(active_index, illusion_slot, target)
    row = _event_data(kind, source, target, slot, detail, cause, move, before, after, hp_change)
    index = jnp.where(enabled & room, e.count, CAPACITY)
    e = e.replace(data=e.data.at[index].set(row.reshape(len(INT_FIELDS)), mode='drop'),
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
    return jnp.stack(columns, axis=-1)


def emit_boost_changes(state, target, before, after):
    """Record changed stages in normal-stat then accuracy/evasion order."""
    target = jnp.asarray(target, jnp.int32).reshape(())
    slot, apparent = _event_slots(state.active_index, state.illusion_slot, target)
    events = _append_boost_changes(state.events, state.event_context, target, slot, apparent, before, after)
    return state.replace(events=events)


@jax.jit
def _append_boost_changes(events, context, target, slot, apparent, before, after):
    """Compact ordered boost rows and append the ones that fit in the buffer."""
    stats = jnp.arange(before.size, dtype=jnp.int32)
    changed = before != after
    # The small prefix sum lowers to elementwise adds and slices under vmap.
    ranks = jax.lax.associative_scan(jnp.add, changed.astype(jnp.int32))
    count = events.count + ranks[-1]
    destinations = events.count + ranks - 1
    fits = changed & (destinations < CAPACITY)
    # Distinct out-of-range indices let the scatter drop unused rows.
    indices = jnp.where(fits, destinations, CAPACITY + stats)
    rows = _event_data(EventKind.BOOST, context.source, target, slot, stats,
                       context.cause, context.move_id, before, after, 0)
    return events.replace(
        data=events.data.at[indices].set(rows, mode='drop', unique_indices=True),
        hp_fraction_change=events.hp_fraction_change.at[indices].set(0., mode='drop', unique_indices=True),
        apparent_slot=events.apparent_slot.at[indices].set(apparent, mode='drop', unique_indices=True),
        count=jnp.minimum(count, CAPACITY),
        overflow=events.overflow | (count > CAPACITY),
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
                         a, b, 0, 0., a != b, illusion_slot), None
