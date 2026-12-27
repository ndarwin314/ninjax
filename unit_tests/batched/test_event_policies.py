"""Validate policy selection with traced batched inputs."""
import jax
import jax.numpy as jnp
import numpy as np
import pytest

from tools.event_policies import _choose_player


@pytest.mark.parametrize('policy', range(5))
def test_legal_and_forced_actions(policy):
    """Forced and ordinary choices remain legal with deterministic keys."""
    keys = jax.random.split(jax.random.key(policy), 1000)
    mask = jnp.zeros(15, bool).at[jnp.array([0, 1, 2, 8, 9])].set(True)
    tera = mask.at[8:].set(False)
    status = jnp.array([False, False, True, True])
    power = jnp.array([30, 100, 0, 0])
    choose = jax.jit(jax.vmap(_choose_player, in_axes=(0, None, None, None, None, None)))
    selected, transformed = choose(keys, policy, mask, tera, status, power)
    selected, transformed = np.asarray(selected), np.asarray(transformed)
    assert np.all(np.asarray(mask)[selected])
    assert np.all(~transformed | np.asarray(tera)[selected])
    if policy == 1:
        assert np.mean(selected == 1) > .8
    if policy == 2:
        assert np.mean(selected >= 8) > .6
    if policy == 3:
        assert np.mean(selected == 2) > .8
    for forced in (4, 5, 8, 14):
        single = jnp.arange(15) == forced
        actual, _ = choose(keys[:4], policy, single, single & (jnp.arange(15) < 5), status, power)
        np.testing.assert_array_equal(actual, forced)
