"""Transformed Custap ordering-time item callbacks."""
import jax
import jax.numpy as jnp
import pytest

from ninjax.enums.items import ItemEnum as I
from ninjax.enums.moves import MoveType
from ninjax.side.item_effects import custap_priorities
from ninjax.side.updates import update_active_fields
from unit_tests.battle.test_battle import neutral_type


def queued_custap(state):
    """Apply one queued choice for each side."""
    return custap_priorities(state, jnp.array([MoveType.PHYSICAL, MoveType.STATUS]),
                             jnp.zeros(2, jnp.int32), jnp.ones(2, bool))


def repeat_queue(state, _):
    """Carry consumed berry state across an additional queued decision."""
    state, priorities = queued_custap(state)
    return state, priorities


@pytest.mark.jit
def test_custap_batches_and_does_not_repeat_in_scan(neutral_type):
    """Batched HP thresholds remain independent, and a berry is consumed once."""
    _, state = neutral_type
    state = update_active_fields(state, 0, item=jnp.array([I.CUSTAP_BERRY]))
    max_hp = state.active_stats(0)[0]
    eligible = update_active_fields(state, 0, current_hp=jnp.array([max_hp // 4]))
    ineligible = update_active_fields(state, 0, current_hp=jnp.array([max_hp // 2]))
    states = jax.tree.map(lambda first, second: jnp.stack((first, second)), eligible, ineligible)
    out, priorities = jax.jit(jax.vmap(queued_custap))(states)
    assert jnp.array_equal(priorities[:, 0], jnp.array([1, 0]))
    assert jnp.array_equal(out.team.item[:, 0, 0, 0], jnp.array([I.NONE, I.CUSTAP_BERRY]))
    _, repeated = jax.jit(lambda carry: jax.lax.scan(repeat_queue, carry, None, length=2))(eligible)
    assert jnp.array_equal(repeated[:, 0], jnp.array([1, 0]))
