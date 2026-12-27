"""Immutable shared move definitions and compact per-slot state."""
from dataclasses import fields, is_dataclass
import hashlib

import jax
import jax.numpy as jnp
import numpy as np
from flax import struct

from ninjax.tree import ArrayTree


_MUTABLE = frozenset(('current_pp', 'max_pp', 'disabled'))


def _leaves_with_names(move):
    """Return the named leaves of a move in JAX's stable tree order."""
    pairs, _ = jax.tree_util.tree_flatten_with_path(move)
    return [(jax.tree_util.keystr(path).lstrip('.'), np.asarray(value)) for path, value in pairs]


def _signature(leaves):
    """Key immutable fields by shape, dtype and exact bit pattern."""
    return tuple((name, array.dtype.str, array.shape, array.tobytes())
                 for name, array in leaves if name not in _MUTABLE)


def _freeze_host(tree):
    """Put normalized move leaves back on the host without rebuilding trees."""
    for item in fields(tree):
        value = getattr(tree, item.name)
        if is_dataclass(value):
            _freeze_host(value)
        else:
            array = np.asarray(value)
            array.flags.writeable = False
            object.__setattr__(tree, item.name, array)


class MoveCatalogue:
    """Host-resident fixed catalogue shared as static PyTree metadata.

    The rows are immutable numpy arrays. A compiled lookup embeds only its
    requested columns, while no catalogue leaves occur in a battle state.
    Row zero represents an all-zero historical record, and row one is the
    empty move built by the team constructor.
    """

    def __init__(self, rows, id_to_row, sword_rows, shield_rows):
        """Freeze the projected rows and build the host import index."""
        self.rows = jax.tree.map(lambda *values: np.stack(tuple(np.asarray(x) for x in values)), *rows)
        _freeze_host(self.rows)
        self.id_to_row = np.asarray(id_to_row, dtype=np.int32)
        self.sword_rows = np.asarray(sword_rows, dtype=np.int32)
        self.shield_rows = np.asarray(shield_rows, dtype=np.int32)
        for array in (self.id_to_row, self.sword_rows, self.shield_rows):
            array.flags.writeable = False
        self._index = {}
        for index, move in enumerate(rows):
            self._index.setdefault(_signature(_leaves_with_names(move)), index)
        digest = hashlib.sha256(b'ninjax-move-catalogue-v1')
        for name, leaf in _leaves_with_names(self.rows):
            digest.update(name.encode())
            digest.update(leaf.dtype.str.encode())
            digest.update(repr(leaf.shape).encode())
            digest.update(leaf.tobytes())
        for array in (self.id_to_row, self.sword_rows, self.shield_rows):
            digest.update(array.tobytes())
        self.fingerprint = digest.hexdigest()

    def __hash__(self):
        """Keep identical tables compatible across replay worker boundaries."""
        return hash(self.fingerprint)

    def __eq__(self, other):
        """Only share a PyTree layout when every row and mapping matches."""
        return isinstance(other, MoveCatalogue) and self.fingerprint == other.fingerprint

    def __setstate__(self, state):
        """Restore NumPy write protection after a trusted snapshot round trip."""
        self.__dict__.update(state)
        _freeze_host(self.rows)
        for array in (self.id_to_row, self.sword_rows, self.shield_rows):
            array.flags.writeable = False

    def encode(self, moves):
        """Import arbitrary-shaped concrete moves, rejecting unknown definitions."""
        leaves = _leaves_with_names(moves)
        shape = np.shape(moves.current_pp)[:-1]
        size = int(np.prod(shape, dtype=int)) if shape else 1
        flattened = [(name, value.reshape((size,) + value.shape[len(shape):])) for name, value in leaves]
        result = []
        for index in range(size):
            signature = _signature([(name, value[index]) for name, value in flattened])
            if signature not in self._index:
                raise ValueError(f'move at index {np.unravel_index(index, shape) if shape else ()} is not in catalogue')
            result.append(self._index[signature])
        row = jnp.asarray(np.asarray(result, dtype=np.int32).reshape(shape + (1,)))
        return MoveSlots(row=row, current_pp=jnp.asarray(moves.current_pp),
                         max_pp=jnp.asarray(moves.max_pp), disabled=jnp.asarray(moves.disabled), catalogue=self)


class MoveSlots(ArrayTree):
    """Row references and mutable slot values with shape (..., 1)."""

    row: jax.Array
    current_pp: jax.Array
    max_pp: jax.Array
    disabled: jax.Array
    catalogue: MoveCatalogue = struct.field(pytree_node=False)

    def field(self, name):
        """Gather one definition field or return a mutable slot field."""
        if name in _MUTABLE:
            return getattr(self, name)
        return jax.tree.map(lambda column: jnp.asarray(column)[self.row[..., 0]],
                            getattr(self.catalogue.rows, name))

    @property
    def sleep_talk_eligible(self):
        """Read eligibility without resolving four complete moves."""
        return self.field('sleep_talk_eligible')

    @property
    def pressure_target(self):
        """Read targeting policy for the selected or called move."""
        return self.field('pressure_target')

    @property
    def identifier(self):
        """Return each row's public move identifier."""
        return self.field('identifier')

    @property
    def native_pp(self):
        """Return the native PP for each definition."""
        return self.field('native_pp')

    @property
    def implemented(self):
        """Return whether each definition is implemented."""
        return self.field('implemented')

    @property
    def move_flags(self):
        """Return the flags for each definition."""
        return self.field('move_flags')

    def resolve(self):
        """Gather complete move definitions and apply the slot values."""
        indices = self.row[..., 0]
        resolved = jax.tree.map(lambda value: jnp.asarray(value)[indices], self.catalogue.rows)
        return resolved.replace(current_pp=self.current_pp, max_pp=self.max_pp, disabled=self.disabled)

    def zeros(self, shape):
        """Allocate all-zero historical records for the given entity shape."""
        shape = tuple(shape) + (1,)
        return self.replace(row=jnp.zeros(shape, jnp.int32), current_pp=jnp.zeros(shape, jnp.int32),
                            max_pp=jnp.zeros(shape, jnp.int32), disabled=jnp.zeros(shape, jnp.bool_))

    def from_id(self, identifier):
        """Create slots from known public IDs, using their canonical rows.

        Unknown concrete IDs raise. Traced callers must supply catalogue IDs;
        unknown dynamic values resolve to the empty historical sentinel.
        """
        identifier = jnp.asarray(identifier, dtype=jnp.int32)
        if identifier.shape[-1:] != (1,):
            raise ValueError('Expected public move IDs with shape (..., 1)')
        if not isinstance(identifier, jax.core.Tracer):
            value = np.asarray(identifier)
            if np.any(value < 0) or np.any(value >= len(self.catalogue.id_to_row)):
                raise ValueError('move identifier outside the catalogue')
            if np.any(self.catalogue.id_to_row[value] < 0):
                raise ValueError('move identifier absent from the catalogue')
        lookup = jnp.asarray(self.catalogue.id_to_row)
        valid = (identifier >= 0) & (identifier < len(self.catalogue.id_to_row))
        selected = lookup[jnp.clip(identifier, 0, len(self.catalogue.id_to_row) - 1)]
        row = jnp.where(valid & (selected >= 0), selected, 0)
        indices = row[..., 0]
        defaults = self.catalogue.rows
        return self.replace(row=row, current_pp=jnp.asarray(defaults.current_pp)[indices],
                            max_pp=jnp.asarray(defaults.max_pp)[indices],
                            disabled=jnp.asarray(defaults.disabled)[indices])

    def crowned(self, sword):
        """Convert Iron Head rows while retaining their original derived fields."""
        indices = self.row[..., 0]
        sword_rows = jnp.asarray(self.catalogue.sword_rows)[indices][..., None]
        shield_rows = jnp.asarray(self.catalogue.shield_rows)[indices][..., None]
        selected = jnp.where(sword, sword_rows, shield_rows)
        is_iron_head = self.identifier == 442
        return self.replace(row=jnp.where(is_iron_head, selected, self.row),
                            current_pp=jnp.where(is_iron_head, 8, self.current_pp),
                            max_pp=jnp.where(is_iron_head, 8, self.max_pp))
