"""Compare full damage results across scalar and vector stage selection."""
import jax
import jax.numpy as jnp
import numpy as np
import pytest

from ninjax.enums.abilities import AbilityEnum
from ninjax.moves.hit_resolution import resolve_damaging_hit
from ninjax.side.updates import update_active
from ninjax.teams.construction import make_move
from unit_tests.battle.test_battle import neutral_type


@pytest.mark.parametrize("name,player,unaware", [
    ("Foul Play", 0, 1), ("Body Press", 1, 1), ("Shadow Ball", 0, None),
])
def test_selected_stat_hit(neutral_type, name, player, unaware):
    """Cover borrowed stats, swapped defenses, stage suppression and both sides."""
    key, state = neutral_type
    stages = jnp.array([[0, -3, 2, 4, -1, 0], [0, 5, -2, 1, 3, 0]])
    state = state.replace(boosts=state.boosts.replace(normal_boosts=stages),
                          wonder_room_duration=jnp.ones_like(state.wonder_room_duration))
    if unaware is not None:
        mon = state.active[unaware]
        state = update_active(state, unaware, mon.replace(ability=jnp.array([AbilityEnum.UNAWARE])))
    args = (key, state, player, make_move(name))
    expected = resolve_damaging_hit(*args)
    actual = resolve_damaging_hit(*args, scalar_stats=True)
    assert jax.tree.structure(expected) == jax.tree.structure(actual)
    for left, right in zip(jax.tree.leaves(expected), jax.tree.leaves(actual), strict=True):
        if jax.dtypes.issubdtype(left.dtype, jax.dtypes.prng_key):
            left, right = jax.random.key_data(left), jax.random.key_data(right)
        np.testing.assert_array_equal(left, right)
