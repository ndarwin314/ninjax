"""Compare event-delta mechanics against the original full-history callbacks."""
from functools import partial

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from ninjax.enums.abilities import AbilityEnum as A
from ninjax.enums.items import ItemEnum
from ninjax.records.events import gate_events
from ninjax.side.updates import update_active_fields
from tools.phase_six_g_mechanics import mechanic
from unit_tests.battle.test_battle import neutral_type


def _lane(state, lane):
    """Vary both players, abilities, contact, gating and available event slots."""
    player = lane % 2
    own = jnp.array([A.NONE, A.DEFIANT, A.COMPETITIVE, A.MIRROR_ARMOR,
                     A.INTIMIDATE, A.WANDERING_SPIRIT])[(lane // 4) % 6]
    other = jnp.array([A.NONE, A.MUMMY, A.LINGERING_AROMA,
                       A.WANDERING_SPIRIT])[(lane // 24) % 4]
    item = jnp.where((lane // 8) % 2, ItemEnum.ABILITY_SHIELD, ItemEnum.LEFTOVERS)
    state = update_active_fields(state, player, ability=own[None], item=item[None])
    state = update_active_fields(state, 1 - player, ability=other[None])
    history = state.events
    capacity = history.data.shape[0]
    count = jnp.select(((lane // 2) % 3 == 0, (lane // 2) % 3 == 1),
                       (capacity, capacity - 1), default=2).astype(jnp.int32)
    # Distinct stale payloads must remain untouched when a write is suppressed.
    history = history.replace(
        data=jnp.full_like(history.data, lane + 20),
        hp_fraction_change=jnp.full_like(history.hp_fraction_change, .375),
        apparent_slot=jnp.full_like(history.apparent_slot, -7),
        apparent_switch_to=jnp.full_like(history.apparent_switch_to, 5),
        count=count, overflow=(lane // 12) % 2 == 0,
    )
    return gate_events(state.replace(events=history), (lane // 2) % 2 == 0)


@pytest.mark.parametrize("name", ["cotton", "compact"])
def test_delta_matches_original_gated_mixed_lanes(neutral_type, name):
    """Preserve ordered rows, stale slots, sticky overflow and every core leaf."""
    _, initial = neutral_type
    lanes = jnp.arange(96, dtype=jnp.int32)
    states = jax.vmap(_lane, in_axes=(None, 0))(initial, lanes)
    reference = jax.jit(jax.vmap(partial(mechanic, name=name, buffered=False)))(states, lanes)
    candidate = jax.jit(jax.vmap(partial(mechanic, name=name, buffered=True)))(states, lanes)
    assert jax.tree.structure(reference) == jax.tree.structure(candidate)
    for actual, expected in zip(jax.tree.leaves(candidate), jax.tree.leaves(reference), strict=True):
        np.testing.assert_array_equal(actual, expected)
    disabled = np.asarray((lanes // 2) % 2 == 1)
    for original, result in zip(jax.tree.leaves(states.events), jax.tree.leaves(candidate.events), strict=True):
        np.testing.assert_array_equal(np.asarray(result)[disabled], np.asarray(original)[disabled])
