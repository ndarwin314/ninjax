"""Build fixed shared move catalogues from projected and custom definitions."""
import jax
import jax.numpy as jnp
import numpy as np

from ninjax.moves.catalogue import MoveCatalogue, _leaves_with_names, _signature
from ninjax.teams.construction import CATALOGUE, make_move


def _crowned_variant(move, identifier):
    """Apply the current crowned-form conversion to one Iron Head definition."""
    return move.replace(identifier=jnp.full_like(move.identifier, identifier),
                        base_power=jnp.full_like(move.base_power, 100),
                        native_pp=jnp.full_like(move.native_pp, 5),
                        current_pp=jnp.full_like(move.current_pp, 8),
                        max_pp=jnp.full_like(move.max_pp, 8),
                        secondaries=move.secondaries.replace(
                            probabilities=jnp.zeros_like(move.secondaries.probabilities)))


def _intern(rows, signatures, move):
    """Keep the first row for each bit-exact immutable definition."""
    signature = _signature(_leaves_with_names(move))
    if signature not in signatures:
        signatures[signature] = len(rows)
        rows.append(move)
    return signatures[signature]


def _custom_rows(move, signatures):
    """Yield unseen definitions after transferring each batched leaf once."""
    shape = np.shape(move.current_pp)[:-1]
    if not shape:
        if _signature(_leaves_with_names(move)) not in signatures:
            yield move
        return
    tree = jax.tree.structure(move)
    named = _leaves_with_names(move)
    size = int(np.prod(shape, dtype=int))
    flattened = [(name, value.reshape((size,) + value.shape[len(shape):]))
                 for name, value in named]
    for index in range(size):
        record = [(name, value[index]) for name, value in flattened]
        if _signature(record) not in signatures:
            yield jax.tree_util.tree_unflatten(tree, [value for _, value in record])


def build_catalogue(*moves):
    """Build a shared immutable table with canonical and custom move rows.

    Custom Move trees may have any leading entity axes. The immutable fields
    determine whether a row is shared, while PP and disabled state remain in
    the slot. Two crowned-form variants are generated for each distinct Iron
    Head definition, including custom records. Call once per fixed workload.
    """
    empty = make_move('')
    rows = [jax.tree.map(jnp.zeros_like, empty), empty]
    signatures = {_signature(_leaves_with_names(move)): index for index, move in enumerate(rows)}

    max_id = max(entry['num'] for entry in CATALOGUE.values())
    id_to_row = np.full(max_id + 1, -1, dtype=np.int32)
    id_to_row[0] = 1
    for name, metadata in sorted(CATALOGUE.items(), key=lambda item: item[1]['num']):
        identifier = metadata['num']
        if id_to_row[identifier] >= 0:
            raise ValueError(f'duplicate move identifier {identifier}')
        id_to_row[identifier] = _intern(rows, signatures, make_move(name))
    for move in moves:
        for custom in _custom_rows(move, signatures):
            _intern(rows, signatures, custom)

    # These mappings include custom Iron Head definitions and preserve any
    # fields the form change did not mutate, including flags and flinch data.
    original_count = len(rows)
    variants = {}
    for index in range(original_count):
        move = rows[index]
        if int(np.asarray(move.identifier).reshape(-1)[0]) == 442:
            variants[index] = (_intern(rows, signatures, _crowned_variant(move, 781)),
                               _intern(rows, signatures, _crowned_variant(move, 782)))
    sword = np.arange(len(rows), dtype=np.int32)
    shield = np.arange(len(rows), dtype=np.int32)
    for index, (sword_row, shield_row) in variants.items():
        sword[index], shield[index] = sword_row, shield_row
    return MoveCatalogue(rows, id_to_row, sword, shield)
