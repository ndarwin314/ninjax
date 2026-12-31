"""Regression checks for core-only snapshots and retained event history."""
import jax
import jax.numpy as jnp
import numpy as np
import pytest

from ninjax.battle import rollback, scheduler
from ninjax.battle.environment import Battle
from ninjax.battle.types import BattleAction, BattleParams, EpisodeState, Phase
from ninjax.enums.abilities import AbilityEnum
from ninjax.enums.items import ItemEnum
from ninjax.moves import execution
from ninjax.records.events import EventKind, emit, gate_events
from ninjax.side.updates import update_active_fields
from ninjax.teams.construction import make_move
from unit_tests.battle.test_battle import neutral_type
from unit_tests.reference.test_curated_moves import equip_move
from unit_tests.items.test_leppa_berry import set_pp


def _history(state, count, *, overflow, marker):
    """Give each event leaf a recognizable value, including stale rows."""
    events = state.events
    return events.replace(
        data=jnp.full_like(events.data, marker),
        hp_fraction_change=jnp.full_like(events.hp_fraction_change, marker / 10),
        count=jnp.int32(count),
        overflow=jnp.bool_(overflow),
        apparent_slot=jnp.full_like(events.apparent_slot, marker + 1),
        apparent_switch_to=jnp.full_like(events.apparent_switch_to, marker + 2),
    )


def _episode(key, battle):
    """Construct a decision state without invoking unrelated entry mechanics."""
    return EpisodeState(
        key=key, battle=battle, turn=jnp.int32(3), phase=jnp.int32(Phase.TURN),
        acting_player_mask=jnp.ones(2, bool),
        pending_actions=BattleAction.from_legacy(jnp.full(2, 14, jnp.int32)),
        queued_actor_slot=jnp.zeros(2, jnp.int32), order=jnp.arange(2, dtype=jnp.int32),
        cursor=jnp.int32(0), field_pending=jnp.bool_(False),
        selected=jnp.ones((2, 6), bool), revealed=jnp.zeros((2, 6), bool),
        revealed_moves=jnp.zeros((2, 6, 4), bool),
    )


def _assert_leaves_equal(left, right):
    """Compare all payload leaves, including entries beyond the valid count."""
    assert jax.tree.structure(left) == jax.tree.structure(right)
    for actual, expected in zip(jax.tree.leaves(left), jax.tree.leaves(right), strict=True):
        if hasattr(actual, "dtype") and jax.dtypes.issubdtype(actual.dtype, jax.dtypes.prng_key):
            actual, expected = jax.random.key_data(actual), jax.random.key_data(expected)
        np.testing.assert_array_equal(actual, expected)


def test_core_snapshot_retains_all_core_leaves(neutral_type):
    """Removing history preserves every other battle leaf and the input state."""
    key, state = neutral_type
    state = state.replace(events=_history(state, 3, overflow=True, marker=7))
    assert not hasattr(state.core(), 'events')
    snap_key, core = jax.jit(rollback.snapshot)(key, state)
    assert not hasattr(core, 'events')
    _assert_leaves_equal(core.with_writer(state.events), state)
    np.testing.assert_array_equal(jax.random.key_data(snap_key), jax.random.key_data(key))
    assert int(state.events.count) == 3
    assert state.events.overflow


@pytest.mark.parametrize("accept", [False, True])
def test_core_rollback_selects_key_and_state_but_retains_history(neutral_type, accept):
    """Both outcomes keep the live event buffer, including metadata and stale rows."""
    old_key, old_state = neutral_type
    new_key = jax.random.key(313)
    old_state = old_state.replace(turn_number=jnp.int32(2))
    new_state = old_state.replace(turn_number=jnp.int32(9),
                                  events=_history(old_state, 2, overflow=True, marker=17))
    snap = rollback.snapshot(old_key, old_state)
    key, state = jax.jit(rollback.choose_core)(jnp.bool_(accept), (new_key, new_state), snap)
    expected_key = new_key if accept else old_key
    assert int(state.turn_number) == (9 if accept else 2)
    np.testing.assert_array_equal(jax.random.key_data(key), jax.random.key_data(expected_key))
    _assert_leaves_equal(state.events, new_state.events)


@pytest.mark.parametrize("separate", [True, False])
def test_action_snapshot_records_preaction_count(neutral_type, separate):
    """The scheduler keeps the old event cursor without retaining historical arrays."""
    key, state = neutral_type
    state = state.replace(events=_history(state, 5, overflow=True, marker=23))
    episode = _episode(key, state)
    if separate:
        episode = episode.separate_history()
    snapshot, count = jax.jit(scheduler._action_snapshot)(episode)
    assert not hasattr(snapshot.battle, 'events')
    assert int(count) == 5
    assert snapshot.battle.turn_number == episode.battle.turn_number
    np.testing.assert_array_equal(jax.random.key_data(snapshot.key), jax.random.key_data(key))
    assert snapshot.transition_events is None
    _assert_leaves_equal(snapshot.with_transition_events(state.events), episode.separate_history())
    assert int(episode.event_history.count) == 5
    assert episode.event_history.overflow


def test_core_rejected_decision_preserves_history(neutral_type):
    """A rejected action exposes the previous transition to both players."""
    key, battle = neutral_type
    env = Battle(battle.team)
    state = _episode(key, emit(battle, EventKind.MOVE, 0, detail=33))
    with jax.disable_jit():
        expected = env.observe(state)
        rejected, timestep = env.step(state, jnp.array([-1, -1]))
    assert timestep.extras["invalid_action"]
    assert not hasattr(rejected.battle, 'events')
    _assert_leaves_equal(rejected.transition_events, state.event_history)
    _assert_leaves_equal(timestep.observation.transitions, expected.transitions)
    np.testing.assert_array_equal(jax.random.key_data(rejected.key), jax.random.key_data(key))


@pytest.mark.parametrize("enabled", [True, False])
def test_called_move_cleanup_keeps_writer(neutral_type, enabled):
    """Leppa writes through the live gate between two core-only restorations."""
    key, state = neutral_type
    state = set_pp(equip_move(state, "Copycat"), 0, 0, 0, 20)
    state = update_active_fields(state, 0, item=jnp.array([ItemEnum.LEPPA_BERRY]))
    original = state.active_moves(0, 0)
    called = make_move("Tackle")
    state = execution._install_called_move(state, player=0, index=0, called=called, continued=False)
    state = gate_events(state, enabled)
    _, result = execution._finish_called_move(
        key, state, 0, 0, True, True, called, 0, original, jnp.int32(383), False, False)
    assert result.active_move_field("identifier", 0)[0, 0] == 383
    assert result.active_move_field("current_pp", 0)[0, 0] == 10
    assert result.events.enabled == enabled
    if enabled:
        assert result.events.count > state.events.count
    else:
        _assert_leaves_equal(result.events, state.events)

def test_public_reset_step_and_observe_own_history_at_episode_boundary(neutral_type):
    """Entry events, rejection and accepted switch rows share the outer writer contract."""
    key, battle = neutral_type
    team = battle.team.replace(ability=battle.team.ability.at[0, 0, 0].set(AbilityEnum.DROUGHT))
    env = Battle(team)
    with jax.disable_jit():
        initial, first = env.reset(key)
        assert not hasattr(initial.battle, 'events')
        assert initial.transition_events.count > 0
        assert initial.transition_events.kind[0] == EventKind.ABILITY
        _assert_leaves_equal(first.observation.transitions, env.observe(initial).transitions)

        rejected, invalid = env.step(initial, jnp.array([-1, -1]))
        assert invalid.extras["invalid_action"]
        _assert_leaves_equal(rejected, initial)
        _assert_leaves_equal(invalid.observation.transitions, first.observation.transitions)

        after, timestep = env.step(rejected, jnp.array([9, 10]))
        assert not hasattr(after.battle, 'events')
        assert not timestep.extras["invalid_action"]
        assert after.turn == 1
        np.testing.assert_array_equal(after.battle.active_index[:, 0], [1, 2])
        rows = after.transition_events
        switches = rows.valid & (rows.kind == EventKind.SWITCH)
        assert jnp.count_nonzero(switches) == 2
        assert rows.kind[0] == EventKind.SWITCH
        _assert_leaves_equal(timestep.observation.transitions, env.observe(after).transitions)
        paths, _ = jax.tree_util.tree_flatten_with_path(after)
        assert not any(".battle.events" in jax.tree_util.keystr(path) for path, _ in paths)


def test_team_preview_commits_entry_events_to_outer_transition(neutral_type):
    """Starting selected leads replaces the preview transition and exposes both views."""
    key, battle = neutral_type
    team = battle.team.replace(ability=battle.team.ability.at[0, 1, 0].set(AbilityEnum.DRIZZLE))
    env = Battle(team, BattleParams(team_preview=True))
    selected = jnp.zeros((2, 6), bool).at[0, 1].set(True).at[1, 2].set(True)
    action = BattleAction.from_legacy(jnp.array([14, 14])).replace(selection=selected)
    with jax.disable_jit():
        initial, _ = env.reset(key)
        assert not hasattr(initial.battle, 'events')
        assert initial.transition_events.count == 0
        after, timestep = env.step(initial, action)
        assert not hasattr(after.battle, 'events')
        assert after.phase == Phase.TURN
        assert not timestep.extras["invalid_action"]
        assert after.transition_events.kind[0] == EventKind.ABILITY
        _assert_leaves_equal(timestep.observation.transitions, env.observe(after).transitions)

def _announce_test_move(key, battle, *, chosen, player):
    """Emit one move and update its used-slot marker without running damage."""
    slot = battle.active_index[player, 0]
    move_id = battle.active_moves(player, chosen.index).identifier[0]
    battle = battle.replace(event_context=battle.event_context.replace(source=player),
                            used_move_ids=battle.used_move_ids.at[player, slot, chosen.index].set(move_id))
    return key, emit(battle, EventKind.MOVE, player, detail=move_id)


def test_outer_action_drops_move_that_cannot_fit(neutral_type, monkeypatch):
    """The local scalar writer matches live history when an announcement saturates."""
    key, battle = neutral_type
    battle = equip_move(battle, 'Tackle')
    monkeypatch.setattr(scheduler, '_dispatch_queued_action', _announce_test_move)
    pending = BattleAction.from_legacy(jnp.array([0, 14]))
    capacity = battle.events.data.shape[0]
    with jax.disable_jit():
        for remaining in (0, 1):
            history = battle.events.replace(count=jnp.int32(capacity - remaining))
            legacy = _episode(key, battle.replace(events=history)).replace(pending_actions=pending)
            expected = scheduler._execute_queued_action(legacy).separate_history()
            actual = scheduler._execute_queued_action(legacy.separate_history())
            assert not hasattr(actual.battle, 'events')
            assert bool(actual.revealed_moves[0, 0, 0]) == bool(remaining)
            _assert_leaves_equal(actual, expected)
