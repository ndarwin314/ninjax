"""Opt-in batched and scanned compatibility checks."""
import jax
import jax.numpy as jnp
import pytest

from ninjax.calculations.stats import StatBoosts
from ninjax.records.events import CAPACITY, Cause, EventKind, emit
from ninjax.side.updates import set_boosts, update_active_fields
from unit_tests.battle.test_battle import neutral_type


@pytest.mark.jit
def test_field_updates_compile_with_dynamic_player(neutral_type):
    """Field names are static while player indices and values batch and scan."""
    _, state = neutral_type
    state = state.replace(active_index=jnp.array([[2], [4]], jnp.int32))
    def update(player):
        """Modify only the selected active slot's HP."""
        return update_active_fields(state, player, current_hp=jnp.array([19])).team.current_hp
    players = jnp.arange(2)
    batched = jax.jit(jax.vmap(update))(players)
    _, scanned = jax.jit(lambda rows: jax.lax.scan(
        lambda carry, row: (carry, update(row)), None, rows))(players)
    assert jnp.array_equal(batched, scanned)
    for player in range(2):
        expected = state.team.current_hp.at[player, state.active_index[player, 0], 0].set(19)
        assert jnp.array_equal(batched[player], expected)


@pytest.mark.jit
def test_boost_events_batch_order_capacity_and_attribution(neutral_type):
    """Match scalar event appends for mixed stages, targets and available space."""
    _, state = neutral_type
    state = state.replace(
        active_index=jnp.array([[2], [4]], jnp.int32), illusion_slot=jnp.array([5, -1], jnp.int32),
        event_context=state.event_context.replace(source=jnp.int32(1), cause=jnp.int32(Cause.MOVE),
                                                  move_id=jnp.int32(45)),
    )
    recorded = emit(state, EventKind.HP, 0, hp_fraction_change=-.125)
    states = [recorded.replace(events=recorded.events.replace(count=jnp.int32(count), overflow=jnp.bool_(overflow)))
              for count, overflow in ((1, False), (CAPACITY - 2, False), (CAPACITY, False), (CAPACITY, True))]
    stages = StatBoosts(normal_boosts=jnp.array([0, 2, 0, -1, 0, 0]), acc_boosts=jnp.array([-2, 0]))
    stage_rows = [stages, stages, StatBoosts(), StatBoosts()]
    targets = jnp.array([0, 1, 0, 1], jnp.int32)
    batch = jax.tree.map(lambda *leaves: jnp.stack(leaves), *states)
    changes = jax.tree.map(lambda *leaves: jnp.stack(leaves), *stage_rows)
    actual = jax.jit(jax.vmap(set_boosts))(batch, targets, changes)

    for lane, (original, player, boosts) in enumerate(zip(states, targets, stage_rows, strict=True)):
        expected = original
        for stat, value in enumerate(jnp.concatenate((boosts.normal_boosts, boosts.acc_boosts))):
            expected = emit(expected, EventKind.BOOST, player, stat, 0, value, enabled=value != 0)
        for rows, expected_rows in zip(jax.tree.leaves(actual.events), jax.tree.leaves(expected.events), strict=True):
            assert jnp.array_equal(rows[lane], expected_rows)
    assert jnp.array_equal(actual.events.overflow, jnp.array([False, True, False, True]))
    assert jnp.array_equal(actual.events.detail[0, 1:4], jnp.array([1, 3, 6]))
    assert jnp.array_equal(actual.events.apparent_slot[0, 1:4], jnp.full(3, 5))
