"""Exercise staged fallback histories with mixed work and speculative setup."""
import jax
import jax.numpy as jnp
import numpy as np

from ninjax.battle import scheduler
from ninjax.battle.types import BattleAction, Phase, Transformation
from ninjax.enums.pokemon import Type
from ninjax.records.events import EventKind, emit, gate_events
from tools import benchmark_staged_step as staged
from unit_tests.battle.test_battle import neutral_type
from unit_tests.battle.test_core_separation import _assert_leaves_equal, _episode


def _prepare(current, *, enabled=True):
    """Simulate a setup callback that always attempts a visible event write."""
    before = scheduler._action_snapshot(current)
    context = gate_events(current.battle_with_writer(), enabled)
    context = emit(context, EventKind.MOVE, 0, detail=73)
    context = context.replace(events=context.events.history())
    chosen = current.pending_actions[0]
    return (before, context, chosen, jnp.int32(0), jnp.bool_(True),
            jnp.int32(0), jnp.bool_(False), jnp.int32(0),
            jnp.zeros(2, jnp.int32), jnp.bool_(False))


def _normalize(context, chosen, player):
    """Use the supplied action directly for the isolated scheduler test."""
    return chosen


def _select(context, chosen, player, *, switch_committed):
    """Select a move without invoking unrelated battle mechanics."""
    return jnp.int32(0), jnp.bool_(False)


def _context(context, player):
    """Preserve the prepared context at the normal action boundary."""
    return context


def _complete(before, key, battle, *_):
    """Stand in for a completed action after it has emitted its setup row."""
    return before[0].replace(key=key, battle=battle).with_transition_events(battle.events)


def _run(state, accepted):
    """Carry the setup writer into the original accepted and rejected branches."""
    metadata, key, context = staged.setup_action((state, False, accepted, accepted))
    assert not hasattr(metadata[0].battle, "events")
    prepared = metadata[1]
    completed = (prepared[0], key, context, *prepared[1:])
    result = staged.retire_action((metadata[0], completed, metadata[2], False,
                                   accepted, accepted))[0]
    return result, metadata[2]


def _input(state, lane):
    """Mix valid work with rejected, terminal and inactive decision lanes."""
    history = state.event_history
    capacity = history.data.shape[0]
    history = history.replace(
        data=jnp.full_like(history.data, lane + 11),
        hp_fraction_change=jnp.full_like(history.hp_fraction_change, .25),
        apparent_slot=jnp.full_like(history.apparent_slot, -3),
        apparent_switch_to=jnp.full_like(history.apparent_switch_to, 4),
        count=jnp.where(lane == 3, capacity, 2).astype(jnp.int32),
        overflow=lane == 4,
    )
    battle = state.battle.replace(winner=jnp.where(lane == 3, 0, -1))
    return state.replace(battle=battle, transition_events=history, cursor=jnp.where(lane == 2, 2, 0),
                         acting_player_mask=jnp.full(2, lane == 4),
                         phase=jnp.where(lane == 5, Phase.TERMINAL, Phase.TURN))


def test_staged_rejected_lanes_retain_every_history_leaf(neutral_type, monkeypatch):
    """A setup write cannot change inactive histories or leak a stale overflow."""
    for name, value in (("setup_queued", _prepare), ("normalize_queued", _normalize),
                        ("action_selection", _select), ("action_context", _context),
                        ("complete_queued", _complete)):
        monkeypatch.setattr(staged, name, value)
    key, battle = neutral_type
    initial = _episode(key, battle).separate_history()
    lanes = jnp.arange(6, dtype=jnp.int32)
    states = jax.vmap(_input, in_axes=(None, 0))(initial, lanes)
    accepted = jnp.array([True, False, True, True, True, False])
    output, work = jax.jit(jax.vmap(_run))(states, accepted)
    np.testing.assert_array_equal(work, [True, False, False, False, False, False])
    for before, after in zip(jax.tree.leaves(states), jax.tree.leaves(output), strict=True):
        if jax.dtypes.issubdtype(before.dtype, jax.dtypes.prng_key):
            before, after = jax.random.key_data(before), jax.random.key_data(after)
        np.testing.assert_array_equal(np.asarray(after)[1:], np.asarray(before)[1:])
    _assert_leaves_equal(jax.tree.map(lambda value: value[0], output.event_history),
                         emit(jax.tree.map(lambda value: value[0], states.battle_with_writer()),
                              EventKind.MOVE, 0, detail=73).events)


def test_real_setup_suppresses_inactive_tera_and_dancer(neutral_type):
    """Prove the two production setup writers respect the staged work predicate."""
    key, battle = neutral_type
    team = battle.team.replace(tera_type=battle.team.tera_type.at[0, 0, 0].set(Type.FIRE))
    request = battle.instruct_request.replace(player=jnp.int32(0), slot=jnp.int32(0),
                                             move_index=jnp.int32(0), dancer=jnp.bool_(True))
    state = _episode(key, battle.replace(team=team, instruct_request=request)).separate_history()
    actions = BattleAction.from_legacy(jnp.zeros(2, jnp.int32))
    actions = actions.replace(transformation=actions.transformation.at[0].set(Transformation.TERA))
    state = state.replace(acting_player_mask=jnp.zeros(2, bool), pending_actions=actions)
    with jax.disable_jit():
        before, active, *_ = scheduler._prepare_queued_action(state)
        assert before[1] > state.event_history.count
        assert active.events.count > before[1]
        metadata, _, inactive = staged.setup_action((state, False, jnp.bool_(False), jnp.bool_(False)))
        assert not hasattr(metadata[0].battle, "events")
        assert not hasattr(metadata[1][0][0].battle, "events")
        _assert_leaves_equal(inactive.events, state.event_history)
