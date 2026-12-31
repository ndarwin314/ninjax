"""Low-memory checks for the scheduler's stored MOVE index."""
import jax
import jax.numpy as jnp
import numpy as np
import pytest

from ninjax.battle.environment import Battle
from ninjax.battle.scheduler import _action_snapshot, _complete_queued_action
from ninjax.battle.types import BattleAction
from ninjax.records.events import Cause, EventKind, _append_event, gate_events, emit, resize_move_announcements
from ninjax.records.pending import commit_pending, empty_pending
from unit_tests.battle.test_battle import neutral_type


def _index_lane(history, enabled):
    """Emit a stale announcement, a reflected MOVE and a gated final MOVE."""
    active = jnp.array([[0], [1]])
    illusion = jnp.array([5, -1])
    history = _append_event(history, active, 0, Cause.MOVE, 1, EventKind.MOVE, 0, 1,
                            0, 0, 0, 0., True, illusion)
    cursor = history.count
    history = _append_event(history, active, 1, Cause.MOVE, 2, EventKind.MOVE, 1, 2,
                            0, 0, 0, 0., True, illusion)
    history = _append_event(history, active, 0, Cause.MOVE, 3, EventKind.MOVE, 0, 3,
                            0, 0, 0, 0., enabled, illusion)
    history = _append_event(history, active, 0, Cause.MOVE, 4, EventKind.MOVE, 1, 4,
                            0, 0, 0, 0., True, illusion)
    ids = jnp.arange(1, 5, dtype=jnp.int32)
    indexed = history.announced_moves(cursor, 0, 0, ids)
    rows = (history.valid & (jnp.arange(history.data.shape[0]) >= cursor) &
            (history.kind == EventKind.MOVE) & (history.source == 0) & (history.slot == 0))
    raw = jnp.any(rows[:, None] & (history.detail[:, None] == ids), axis=0)
    return indexed, raw, history.overflow


def test_compiled_move_index_matches_stored_rows(neutral_type):
    """Check cursor, source, actual slot, disabled writes and saturated queues."""
    _, state = neutral_type
    history = state.events
    cap = history.data.shape[0]
    unbatched = gate_events(state, True).events
    batch = jax.tree.map(lambda x: jnp.stack([x] * 5), unbatched)
    batch = batch.replace(count=jnp.array([0, 0, cap - 2, 0, cap], jnp.int32),
                          enabled=jnp.array([True, True, True, False, True]))
    actual, raw, overflow = jax.jit(jax.vmap(_index_lane))(batch, jnp.array([True, False, True, True, True]))
    np.testing.assert_array_equal(actual, raw)
    np.testing.assert_array_equal(actual[:, 2], [True, False, False, False, False])
    assert not np.any(np.asarray(actual)[:, [0, 1, 3]])
    np.testing.assert_array_equal(overflow, [False, False, True, False, True])


def test_pending_move_commit_rebases_accepted_rows(neutral_type):
    """Import, relocation and projection retain the same sparse prefix."""
    _, state = neutral_type
    state = state.replace(event_context=state.event_context.replace(source=jnp.int32(0)))
    block = state.replace(events=empty_pending(3, track_moves=True))
    block = emit(block, EventKind.HP, 0)
    block = emit(block, EventKind.MOVE, 0, detail=13)
    block = emit(block, EventKind.MOVE, 0, detail=19)
    capacity = state.events.data.shape[0]
    history = state.events.replace(count=jnp.int32(capacity - 2))
    result = jax.jit(commit_pending)(history, block.events)
    ids = jnp.array([13, 19])
    np.testing.assert_array_equal(result.announced_moves(capacity - 1, 0, 0, ids), [True, False])
    legacy = result.replace(announcements=None).with_move_announcements()
    np.testing.assert_array_equal(result.announcements.positions, legacy.announcements.positions)
    smaller = resize_move_announcements(result.announcements, capacity - 1)
    assert smaller.count == 0
    assert result.overflow


@pytest.mark.parametrize(('room', 'dancing', 'disguised', 'called', 'expected'), [
    (True, False, False, False, True),
    (False, False, False, False, False),
    (True, True, False, False, False),
    (True, False, True, False, True),
    (False, False, False, True, True),
])
def test_scheduler_reveals_only_stored_announcements_with_restored_pp(
        neutral_type, room, dancing, disguised, called, expected):
    """Check the actual scheduler tail without compiling an entire action."""
    key, battle = neutral_type
    moves = battle.team.moves
    move_id = 33
    moves = moves.replace(identifier=moves.identifier.at[0, 0, 0, 0].set(move_id),
                          current_pp=moves.current_pp.at[0, 0, 0, 0].set(2))
    with jax.disable_jit():
        episode, _ = Battle(battle.team.replace(moves=moves)).reset(key)
        history = episode.event_history
        history = history.replace(count=jnp.int32(history.data.shape[0] - int(room)))
        episode = episode.with_transition_events(history)
        before = _action_snapshot(episode)

        state = episode.battle_with_writer()
        state = state.replace(event_context=state.event_context.replace(source=jnp.int32(0)),
                              used_move_ids=state.used_move_ids.at[0, 0, 0].set(move_id),
                              illusion_slot=state.illusion_slot.at[0].set(5 if disguised else -1))
        original = state.active_moves(0, 0)
        paid = state.team.moves
        paid = paid.replace(current_pp=paid.current_pp.at[0, 0, 0, 0].set(5))
        state = state.replace(team=state.team.replace(moves=paid))
        if called:
            vol = state.volatile_status
            state = state.replace(volatile_status=vol.replace(called_move=vol.called_move.replace(
                called_move_id=vol.called_move.called_move_id.at[0, 0].set(move_id))))
        if dancing:
            vol = state.volatile_status
            state = state.replace(volatile_status=vol.replace(called_move=vol.called_move.replace(
                caller_pp=vol.called_move.caller_pp.at[0, 0].set(original.current_pp[0]))))
        state = emit(state, EventKind.MOVE, 0, detail=move_id)
        result = _complete_queued_action(
            before, episode.key, state, BattleAction.from_legacy(jnp.int32(0)), 0, jnp.bool_(True),
            original, jnp.bool_(dancing), 0, jnp.zeros(2, jnp.int32), jnp.bool_(dancing))
        assert bool(result.revealed_moves[0, 0, 0]) == expected
        assert result.battle.public_move_ids[0, 0, 0] == (move_id if expected and not disguised else 0)
        assert result.battle.illusion_move_ids[0, 0] == (move_id if expected and disguised else 0)
