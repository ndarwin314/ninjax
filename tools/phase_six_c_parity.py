"""Canonical semantic snapshots for comparing Phase 6C representations."""
import pickle
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

from ninjax.side.property_effects import _pack_bank, _unpack_bank
from ninjax.teams.catalogue_state import expand_battle

_STAT_FIELDS = ('.boost_stat', '.boost_stages', '.self_stat', '.self_stages',
                '.secondaries.stats', '.secondaries.stages',
                '.secondaries.user_stats', '.secondaries.user_stages')


def _check_range(path, values):
    """Reject values that cannot survive compact storage or Growth doubling."""
    values = np.asarray(values)
    low, high = (-64, 63) if path.endswith('.boost_stages') else (-128, 127)
    if np.any((values < low) | (values > high)):
        raise ValueError(f'{path} exceeds the safe compact range [{low}, {high}]')


def validate_legacy_state(state):
    """Validate raw live and legacy saved stat arrays before any narrowing."""
    battle = state.battle
    pairs, _ = jax.tree_util.tree_flatten_with_path(battle.team.moves)
    for path, value in pairs:
        name = jax.tree_util.keystr(path)
        if name.endswith(_STAT_FIELDS):
            _check_range(name, jax.device_get(value))
    bank = battle.active_moves(0)
    single = jax.tree.map(lambda value: value[0], bank)
    def inspect(buffer, reference, label):
        """Check the original integer words before converting the move tree."""
        pairs, _ = jax.tree_util.tree_flatten_with_path(reference)
        words = np.asarray(jax.device_get(buffer))
        if words.dtype != np.int32:
            raise ValueError(f'{label} is not a legacy int32 record')
        offset = 0
        for path, leaf in pairs:
            name = jax.tree_util.keystr(path)
            if name.endswith(_STAT_FIELDS):
                _check_range(label + name, words[offset:offset + leaf.size])
            offset += leaf.size
        if offset != words.size:
            raise ValueError(f'{label} length does not match the move schema')
    for player in range(2):
        inspect(battle.original_moves[player], bank, f'original_moves[{player}]')
        inspect(battle.called_continuations[player], single, f'called_continuations[{player}]')
    inspect(battle.last_executed_move, single, 'last_executed_move')


def _array(value):
    """Move an array to the host while retaining the words of a typed key."""
    if hasattr(value, 'dtype') and jax.dtypes.issubdtype(value.dtype, jax.dtypes.prng_key):
        value = jax.random.key_data(value)
    return np.asarray(jax.device_get(value))


def _store(result, name, value):
    """Capture array values and retain the algorithm identity of typed keys."""
    if hasattr(value, 'dtype') and jax.dtypes.issubdtype(value.dtype, jax.dtypes.prng_key):
        result[name + '#key_impl'] = np.frombuffer(str(jax.random.key_impl(value)).encode(), dtype=np.uint8)
    result[name] = _array(value)


def canonicalize(state, timestep, accepted):
    """Normalize one unbatched result, decoding all three saved move buffers.

    Call this in the process that produced the state, with its representation
    flags still active. For batched results select the same lane first.
    """
    battle = expand_battle(state.battle)
    state = state.replace(battle=battle)
    bank = battle.active_moves(0)
    single = jax.tree.map(lambda x: x[0], bank)
    decoded = {
        "original_moves_0": _unpack_bank(battle.original_moves[0], bank),
        "original_moves_1": _unpack_bank(battle.original_moves[1], bank),
        "last_executed_move": _unpack_bank(battle.last_executed_move, single),
        "called_continuations_0": _unpack_bank(battle.called_continuations[0], single),
        "called_continuations_1": _unpack_bank(battle.called_continuations[1], single),
    }
    # Replace representation-specific buffers with fixed sentinels and compare
    # their decoded contents independently.
    result = {}
    pairs, _ = jax.tree_util.tree_flatten_with_path((state, timestep, accepted))
    skip = ('.original_moves', '.last_executed_move', '.called_continuations')
    for path, value in pairs:
        name = jax.tree_util.keystr(path)
        if not any(part in name for part in skip):
            _store(result, name, value)
    for label, tree in decoded.items():
        pairs, _ = jax.tree_util.tree_flatten_with_path(tree)
        for path, value in pairs:
            _store(result, f"decoded.{label}{jax.tree_util.keystr(path)}", value)
    return result


def convert_legacy_state(state):
    """Convert one legacy int32-buffer state to the process's active schema.

    Inputs must use the legacy int32 saved-record layout and be unbatched.
    """
    validate_legacy_state(state)
    return _convert_legacy_unchecked(state)


def _convert_legacy_unchecked(state):
    """Re-encode one prevalidated legacy state using the active schema."""
    source = state.battle
    state = jax.tree.map(lambda value: value, state)
    battle = state.battle
    bank = battle.active_moves(0)
    single = jax.tree.map(lambda value: value[0], bank)

    def decode(buffer, reference):
        """Read the legacy int32 word layout using the current move shapes."""
        leaves, tree = jax.tree.flatten(reference)
        out, offset = [], 0
        for leaf in leaves:
            words = jnp.asarray(buffer[offset:offset + leaf.size], jnp.int32).reshape(leaf.shape)
            out.append(jax.lax.bitcast_convert_type(words, jnp.float32)
                       if leaf.dtype == jnp.float32 else words.astype(leaf.dtype))
            offset += leaf.size
        return tree.unflatten(out)

    original = jnp.stack([_pack_bank(decode(source.original_moves[i], bank)) for i in range(2)])
    last = _pack_bank(decode(source.last_executed_move, single))
    called = jnp.stack([_pack_bank(decode(source.called_continuations[i], single)) for i in range(2)])
    return state.replace(battle=battle.replace(original_moves=original, last_executed_move=last,
                                               called_continuations=called))


def canonicalize_batch(states, timesteps, accepted, indices=None):
    """Capture selected lanes individually with bounded host memory per lane."""
    count = int(accepted.shape[0])
    chosen = range(count) if indices is None else indices
    for index in chosen:
        if not 0 <= index < count:
            raise IndexError(index)
        lane = lambda tree: jax.tree.map(lambda value: value[index], tree)
        yield int(index), canonicalize(lane(states), lane(timesteps), accepted[index])


def canonicalize_batched(state, timestep, accepted):
    """Normalize every lane, decoding the three record types in batched form."""
    battle = expand_battle(state.battle)
    state = state.replace(battle=battle)
    bank = jax.tree.map(lambda value: value[:, 0, 0], battle.team.moves)
    single = jax.tree.map(lambda value: value[:, 0], bank)
    decode = jax.vmap(_unpack_bank)
    decoded = {
        'original_moves_0': decode(battle.original_moves[:, 0], bank),
        'original_moves_1': decode(battle.original_moves[:, 1], bank),
        'last_executed_move': decode(battle.last_executed_move, single),
        'called_continuations_0': decode(battle.called_continuations[:, 0], single),
        'called_continuations_1': decode(battle.called_continuations[:, 1], single),
    }
    result = {}
    pairs, _ = jax.tree_util.tree_flatten_with_path((state, timestep, accepted))
    skip = ('.original_moves', '.last_executed_move', '.called_continuations')
    for path, value in pairs:
        name = jax.tree_util.keystr(path)
        if not any(part in name for part in skip):
            _store(result, name, value)
    for label, tree in decoded.items():
        pairs, _ = jax.tree_util.tree_flatten_with_path(tree)
        for path, value in pairs:
            _store(result, f'decoded.{label}{jax.tree_util.keystr(path)}', value)
    return result


def convert_legacy_batch(states):
    """Validate and convert every lane in a leading batch."""
    states = states.separate_history()
    pairs, _ = jax.tree_util.tree_flatten_with_path(states.battle.team.moves)
    for path, value in pairs:
        name = jax.tree_util.keystr(path)
        if name.endswith(_STAT_FIELDS):
            _check_range(name, jax.device_get(value))
    battle = states.battle
    bank = jax.tree.map(lambda value: value[0, 0, 0], battle.team.moves)
    single = jax.tree.map(lambda value: value[0], bank)
    def inspect(buffer, reference, label):
        """Validate all lanes' legacy words using the fixed move schema."""
        words = np.asarray(jax.device_get(buffer))
        if words.dtype != np.int32:
            raise ValueError(f'{label} is not a legacy int32 record')
        pairs, _ = jax.tree_util.tree_flatten_with_path(reference)
        offset = 0
        for path, leaf in pairs:
            name = jax.tree_util.keystr(path)
            if name.endswith(_STAT_FIELDS):
                _check_range(label + name, words[..., offset:offset + leaf.size])
            offset += leaf.size
        if offset != words.shape[-1]:
            raise ValueError(f'{label} length does not match the move schema')
    inspect(battle.original_moves, bank, 'original_moves')
    inspect(battle.called_continuations, single, 'called_continuations')
    inspect(battle.last_executed_move, single, 'last_executed_move')
    return jax.vmap(_convert_legacy_unchecked)(states)


def compare(reference, candidate):
    """Return mismatched paths, allowing only integer storage-width differences."""
    differences = []
    for path in sorted(reference.keys() | candidate.keys()):
        if path not in reference or path not in candidate:
            differences.append(path)
            continue
        left, right = reference[path], candidate[path]
        if left.shape != right.shape:
            differences.append(path)
        elif left.dtype != right.dtype and not (
                np.issubdtype(left.dtype, np.integer) and
                np.issubdtype(right.dtype, np.integer) and
                (".boost_stat" in path or ".boost_stages" in path or
                 ".self_stat" in path or ".self_stages" in path or
                 ".secondaries.stats" in path or ".secondaries.stages" in path or
                 ".secondaries.user_stats" in path or ".secondaries.user_stages" in path)):
            differences.append(path)
        elif not np.array_equal(left, right, equal_nan=True):
            differences.append(path)
    return differences


def save(path, snapshot):
    """Write a trusted local snapshot for comparison in another process."""
    with Path(path).open("wb") as stream:
        pickle.dump(snapshot, stream, protocol=5)


def load(path):
    """Load a snapshot created by save from a trusted local source."""
    with Path(path).open("rb") as stream:
        return pickle.load(stream)
