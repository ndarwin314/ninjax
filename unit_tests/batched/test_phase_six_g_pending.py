"""Exercise ordered commits and the staged fallback gates on mixed lanes."""
from functools import partial

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from ninjax.records.events import EventKind, emit, emit_boost_changes, gate_events
from ninjax.records.pending import commit_pending, empty_pending
from tools.phase_six_g_mechanics import mechanic, prepare_lane, rollback
from unit_tests.battle.test_battle import neutral_type


def test_commit_pending():
    """Dropped rows preserve all other fields and sticky overflow."""
    history = empty_pending(4).replace(apparent_switch_to=jnp.arange(4))
    pending = empty_pending(3).replace(count=jnp.int32(2), data=jnp.ones_like(empty_pending(3).data),
                                       apparent_slot=jnp.arange(3), hp_fraction_change=jnp.arange(3)*.25)
    lanes = jnp.arange(5)
    histories = jax.vmap(lambda i: history.replace(count=i, overflow=i == 0))(lanes)
    actual = jax.jit(jax.vmap(commit_pending, in_axes=(0, None)))(histories, pending)
    np.testing.assert_array_equal(actual.count, [2, 3, 4, 4, 4])
    np.testing.assert_array_equal(actual.overflow, [True, False, False, True, True])
    np.testing.assert_array_equal(actual.apparent_switch_to, np.tile(np.arange(4), (5, 1)))
    np.testing.assert_array_equal(actual.hp_fraction_change[2], [0, 0, 0, .25])
    np.testing.assert_array_equal(actual.apparent_slot[2], [0, 0, 0, 1])
    np.testing.assert_array_equal(actual.data[3, :, 0], [0, 0, 0, 1])
    assert commit_pending(history, pending.replace(overflow=True)).overflow


@pytest.mark.parametrize('name', ['cotton', 'contact', 'rollback', 'compact', 'core', 'grouped'])
def test_mechanic_parity(neutral_type, name):
    """Compare both players, saturated buffers, swaps, reflected drops and Fling."""
    _, state = neutral_type
    lanes = jnp.arange(48)
    state = jax.vmap(prepare_lane, in_axes=(None, 0))(state, lanes)
    inputs = (state, lanes)
    if name == 'rollback':
        snapshots = tuple(state.events.replace(data=state.events.data+i, count=state.events.count//i)
                          for i in (1, 2, 3))
        inputs += (snapshots,)
        fn = rollback
    else:
        fn = partial(mechanic, name=name)
    expected = jax.vmap(partial(fn, buffered=False))(*inputs)
    actual = jax.vmap(partial(fn, buffered=True))(*inputs)
    assert jax.tree.structure(expected) == jax.tree.structure(actual)
    for x, y in zip(jax.tree.leaves(expected), jax.tree.leaves(actual), strict=True):
        np.testing.assert_array_equal(x, y)


def _gated_writes(state, enabled):
    """Try scalar, switch, boost, and pending appends under the same gate."""
    state = gate_events(state, enabled)
    state = emit(state, EventKind.MOVE, 0, detail=11)
    state = emit(state, EventKind.SWITCH, 1, apparent_after=4)
    state = emit_boost_changes(state, 0, jnp.zeros(3, jnp.int32), jnp.array([0, 1, -1]))
    pending = emit(state.replace(events=empty_pending(1)), EventKind.ITEM, 0)
    return commit_pending(state.events, pending.events).history()


@pytest.mark.jit
def test_gated_writers(neutral_type):
    """A rejected branch cannot write stale slots, advance count or set overflow."""
    _, state = neutral_type
    actual = jax.jit(jax.vmap(_gated_writes, in_axes=(None, 0)))(state, jnp.array([False, True]))
    for x, y in zip(jax.tree.leaves(actual), jax.tree.leaves(state.events), strict=True):
        np.testing.assert_array_equal(x[0], y)
    assert actual.count[1] == 5
    assert actual.apparent_switch_to[1, 1] == 4
    full = state.replace(events=state.events.replace(count=jnp.int32(state.events.data.shape[0])))
    assert not _gated_writes(full, False).overflow
    assert _gated_writes(full, True).overflow


@pytest.mark.jit
def test_combined_commits_preserve_prefix_and_skip_holes():
    """Distinguish invalid block padding from valid rows and cover partial truncation."""
    first = empty_pending(3).replace(count=jnp.int32(1), apparent_slot=jnp.array([7, 99, 99]))
    second = empty_pending(2).replace(count=jnp.int32(2), apparent_slot=jnp.array([8, 9]))
    history = empty_pending(3).replace(count=jnp.int32(1), apparent_slot=jnp.array([6, 0, 0]))
    out = jax.jit(commit_pending)(history, first, empty_pending(2), second)
    np.testing.assert_array_equal(out.apparent_slot, [6, 7, 8])
    assert out.count == 3
    assert out.overflow
