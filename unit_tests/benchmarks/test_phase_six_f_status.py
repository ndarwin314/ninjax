"""Small parity checks for the Phase 6F status research variants."""
from functools import partial

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from ninjax.enums.abilities import AbilityEnum
from ninjax.records.events import EventKind, emit, gate_events
from ninjax.side.stat_effects import stat_changes
from ninjax.side.updates import update_active_fields
from tools import benchmark_optimized_step as optimized
from tools import phase_six_f_status as candidate
from unit_tests.battle.test_battle import neutral_type


def _simple_status_callback(data, *, kind):
    """Update only selected lanes while keeping a nested synthetic state."""
    assert kind == 'status'
    key, state, _, _, _, _, delayed, effects, ready, branch, forced = data
    selected = effects & ~delayed & ready & (branch == 1) & ~forced
    return jnp.where(selected, key + 100, key), {'value': jnp.where(selected, state['value'] + 10, state['value'])}


@pytest.mark.parametrize('selected_indices', [[], [0], [1, 3], [0, 2, 3]])
def test_compaction_keeps_lane_order_and_falls_back(monkeypatch, selected_indices):
    """Empty, padded, exact-capacity and overflow routes preserve every lane."""
    monkeypatch.setattr(candidate.routes, '_run_compact', _simple_status_callback)
    width = 4
    mask = jnp.isin(jnp.arange(width), jnp.array(selected_indices, dtype=jnp.int32))
    data = (jnp.arange(width), {'value': jnp.arange(width) * 2},
            jnp.zeros(width), jnp.zeros(width), jnp.zeros(width), jnp.zeros(width),
            jnp.zeros(width, dtype=bool), mask, jnp.ones(width, dtype=bool),
            jnp.ones(width, dtype=jnp.int32), jnp.zeros(width, dtype=bool))
    actual = jax.jit(partial(candidate.routes.compact_status, capacity=2))(data)
    expected = _simple_status_callback(data, kind='status')
    for lhs, rhs in zip(jax.tree.leaves(actual), jax.tree.leaves(expected)):
        np.testing.assert_array_equal(lhs, rhs)


@pytest.mark.parametrize('ability', [AbilityEnum.DEFIANT, AbilityEnum.MIRROR_ARMOR, AbilityEnum.CONTRARY])
def test_narrow_scan_preserves_all_state_and_events(neutral_type, ability):
    """Repeated stats, padded entries, opposing reactions and event order match."""
    _, state = neutral_type
    state = update_active_fields(state, 1, ability=jnp.array([ability]))
    indices = jnp.array([2, 0, 6, 2, 3], dtype=jnp.int32)
    amounts = jnp.array([-1, 0, -1, -1, 1], dtype=jnp.int32)
    expected = stat_changes(state, 1, indices, amounts, True, source=0)
    actual = candidate.narrow_stat_changes(state, 1, indices, amounts, True, source=0)
    for lhs, rhs in zip(jax.tree.leaves(actual), jax.tree.leaves(expected)):
        np.testing.assert_array_equal(lhs, rhs)


def test_pending_substitute_order_and_failure(neutral_type):
    """Match the cost, event sequence and already-present Substitute behavior."""
    _, state = neutral_type
    for _ in range(2):
        expected = candidate.status.create_substitute(state, 0)
        actual = candidate.pending_substitute(state, 0)
        for lhs, rhs in zip(jax.tree.leaves(actual), jax.tree.leaves(expected), strict=True):
            np.testing.assert_array_equal(lhs, rhs)
        state = expected


@pytest.mark.parametrize("eligible", [0, 1, 2, 3])
def test_default_status_adapter(monkeypatch, eligible):
    """Lower and execute the routine flat ABI including empty and overflow cases."""

    monkeypatch.setattr(candidate.routes, "_run_compact", _simple_status_callback)
    values = jnp.arange(4)
    mask = values < eligible
    off = jnp.zeros(4, dtype=bool)
    on = ~off
    hit = (values, jnp.ones_like(values), values, values, off, values)
    route = (values, values, values, values, values, values, off, mask, on, hit)
    inputs = ((values, route), values, {"value": values * 2})
    flat, tree = jax.tree.flatten(inputs)
    lowered, out_tree, adapter = optimized.lower_stage(
        "status", None, flat, tree, boundaries={}, queue_only=False, status_capacity=2)
    context, keys, state = out_tree.unflatten(adapter(lowered.compile(), *flat))
    for original, actual in zip(jax.tree.leaves(inputs[0]), jax.tree.leaves(context), strict=True):
        np.testing.assert_array_equal(original, actual)
    np.testing.assert_array_equal(keys, values + 100 * mask)
    np.testing.assert_array_equal(state["value"], values * 2 + 10 * mask)


def _event_route_lane(key, state, player, move, stat, boost, selected, *, kind, scalar_stats=False):
    """Emit a controlled prefix and, when requested, an apparent switch destination."""
    del move, scalar_stats

    def write(index, current):
        """Generate the selected lane's event prefix."""
        return emit(current, EventKind.HP, target=player, detail=index,
                    enabled=selected & (index < stat))

    state = jax.lax.fori_loop(0, 18, write, state)
    state = emit(state, EventKind.SWITCH, target=player, before=0, after=1,
                 apparent_after=jnp.int32(3), enabled=selected & (boost != 0))
    return key + selected.astype(key.dtype), state


@pytest.mark.parametrize(('kind', 'capacity'), [('status', 0), ('status', 2), ('status', 5), ('damage', 0)])
def test_pending_routes_preserve_history_and_replay(neutral_type, monkeypatch, kind, capacity):
    """Compare direct commits, replay, compact fallback, gates and padding."""
    _, state = neutral_type
    width = 5
    states = jax.tree.map(lambda x: jnp.stack([x] * width), state)
    events = states.events
    history_capacity = events.data.shape[1]
    events = events.replace(data=jnp.full_like(events.data, -9),
                            hp_fraction_change=jnp.full_like(events.hp_fraction_change, -.25),
                            apparent_slot=jnp.full_like(events.apparent_slot, -4),
                            apparent_switch_to=jnp.full_like(events.apparent_switch_to, -5),
                            count=jnp.array([0, history_capacity - 1, history_capacity, 4, history_capacity - 1]),
                            overflow=jnp.array([False, False, True, False, False]))
    states = jax.vmap(gate_events)(states.replace(events=events),
                                   jnp.array([True, True, False, True, True]))
    values = jnp.arange(width, dtype=jnp.int32)
    selected = jnp.array([True, False, True, True, True])
    branch = jnp.full(width, 1 if kind == 'status' else 0, dtype=jnp.int32)
    data = (values, states, jnp.array([0, 1, 1, 1, 0]), values,
            jnp.array([18, 2, 2, 2, 18]), jnp.array([0, 0, 0, 1, 0]),
            jnp.zeros(width, bool), selected, jnp.ones(width, bool), branch, jnp.zeros(width, bool))
    monkeypatch.setattr(candidate.routes, '_lane', _event_route_lane)

    def run():
        """Run the selected route boundary using the current static flag."""
        if capacity:
            return jax.jit(partial(candidate.routes.compact_status, capacity=capacity))(data)
        leaves, tree = jax.tree.flatten(data)
        result = jax.jit(partial(candidate.routes._gated_compact, input_tree=tree,
                                 kind=kind))(*leaves)
        return jax.tree.unflatten(jax.tree.structure(data[:2]), result)

    monkeypatch.setattr(candidate.routes.staged_pending_events, 'ENABLED', False)
    expected = run()
    monkeypatch.setattr(candidate.routes.staged_pending_events, 'ENABLED', True)
    actual = run()
    for lhs, rhs in zip(jax.tree.leaves(actual), jax.tree.leaves(expected), strict=True):
        np.testing.assert_array_equal(lhs, rhs)
    assert actual[1].events.count[0] == 18
    assert actual[1].events.apparent_switch_to[3, 6] == 3
    assert actual[1].events.count[2] == history_capacity
    assert actual[1].events.count[4] == history_capacity
    assert actual[1].events.overflow[4]
    assert actual[1].events.apparent_switch_to[4, -1] == -5
