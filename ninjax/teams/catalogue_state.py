"""Host conversion of existing teams and battle snapshots to shared move rows."""
import jax

from ninjax.moves.catalogue import MoveSlots
from ninjax.side.property_effects import _pack_bank, _unpack_bank
from ninjax.teams.move_catalogue import build_catalogue


def compact_team(team, catalogue=None):
    """Encode a complete team or batch together before tracing reset or refill."""
    if isinstance(team.moves, MoveSlots):
        if catalogue is not None and team.moves.catalogue != catalogue:
            raise ValueError('Expand slots before converting to a different catalogue')
        return team
    if catalogue is None:
        catalogue = build_catalogue(team.moves)
    return team.replace(moves=catalogue.encode(team.moves))


def _map_records(fn, axes):
    """Map a saved-record codec over leading batch and player dimensions."""
    for _ in range(axes):
        fn = jax.vmap(fn)
    return fn


def _decode_saved(buffer, reference):
    """Unpack records using a single slot or four-slot bank as the template."""
    decode = _unpack_bank
    for _ in range(buffer.ndim - 1):
        decode = jax.vmap(decode, in_axes=(0, None))
    return decode(buffer, reference)


def move_records(battle):
    """Extract live and off-bank definitions before freezing a shared workload."""
    live = battle.team.moves
    bank = live[(0,) * (live.current_pp.ndim - 2)]
    single = bank[0]
    return (live, _decode_saved(battle.original_moves, bank),
            _decode_saved(battle.last_executed_move, single),
            _decode_saved(battle.called_continuations, single))


def compact_battle(battle, catalogue=None):
    """Intern all live and historical definitions, including off-bank moves.

    Accepts leading batch axes. The packed input must use the current process's
    codec. Convert legacy benchmark captures to the active codec first.
    """
    if isinstance(battle.team.moves, MoveSlots):
        compact_team(battle.team, catalogue)
        return battle
    live, originals, last, called = move_records(battle)
    if catalogue is None:
        catalogue = build_catalogue(live, originals, last, called)
    return battle.replace(team=compact_team(battle.team, catalogue),
                          original_moves=catalogue.encode(originals),
                          last_executed_move=catalogue.encode(last),
                          called_continuations=catalogue.encode(called))


def expand_battle(battle):
    """Reconstruct the current process's full records for semantic comparisons."""
    if not isinstance(battle.team.moves, MoveSlots):
        return battle
    batch_dims = battle.last_executed_move.row.ndim - 1
    pack_players = _map_records(_pack_bank, batch_dims + 1)
    pack_last = _map_records(_pack_bank, batch_dims)
    return battle.replace(team=battle.team.replace(moves=battle.team.moves.resolve()),
                          original_moves=pack_players(battle.original_moves.resolve()),
                          last_executed_move=pack_last(battle.last_executed_move.resolve()),
                          called_continuations=pack_players(battle.called_continuations.resolve()))
