"""Run both sleep rules through one transformed status function."""
import jax
import jax.numpy as jnp
import pytest

from ninjax.enums.pokemon import Status
from ninjax.records.events import Cause
from ninjax.side.status_effects import set_status
from ninjax.tree import stack
from unit_tests.battle.test_battle import neutral_type


def _sleep_after_switch(carry, slot):
    """Resolve each sleep attempt against a different living slot."""
    key, state = carry
    state = state.replace(active_index=state.active_index.at[1, 0].set(slot))
    key, state = set_status(key, state, 1, jnp.array([Status.SLEEP]), source=0, cause=Cause.MOVE)
    return (key, state), state.active_field('status', 1)[0]


def _attempts(key, state):
    """Keep one battle's sleep provenance across scanned decisions."""
    _, results = jax.lax.scan(_sleep_after_switch, (key, state), jnp.arange(2))
    return results


@pytest.mark.jit
def test_sleep_modes_under_vmap_and_scan(neutral_type):
    """Compile battles with distinct modes through the same status path."""
    key, state = neutral_type
    modes = stack([state, state.replace(sleep_clause=jnp.bool_(True))])
    results = jax.jit(jax.vmap(_attempts))(jax.random.split(key, 2), modes)
    assert jnp.array_equal(results, jnp.array([[Status.SLEEP, Status.SLEEP], [Status.SLEEP, Status.NONE]]))
