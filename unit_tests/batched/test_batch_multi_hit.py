"""Opt-in batched and scanned compatibility checks."""
import jax
import jax.numpy as jnp
import numpy as np
import pytest

from ninjax.enums.abilities import AbilityEnum as A
from ninjax.enums.items import ItemEnum as I
from ninjax.enums.moves import HitRule
from ninjax.moves.multi_hit import resolve_multi_hit, sample_hit_count
from ninjax.records.hits import HitOutcome
from ninjax.teams.construction import make_move
from ninjax.tree import stack
from unit_tests.battle.test_battle import neutral_type


def test_counts_distribution_and_modifiers():
    """Check Gen 9 hit distributions and hit-count modifiers."""
    keys = jax.random.split(jax.random.key(9), 20000)
    draw = jax.jit(jax.vmap(sample_hit_count, in_axes=(0, None, None, None)))
    _, single = draw(keys, HitRule.SINGLE, A.NONE, I.NONE)
    assert jnp.all(single == 1)
    _, values = draw(keys, HitRule.TWO_TO_FIVE, A.NONE, I.NONE)
    frequencies = jnp.bincount(values, length=6) / values.size
    assert jnp.all(jnp.abs(frequencies[2:6] - jnp.array([.35, .35, .15, .15])) < .015)
    _, dice = draw(keys, HitRule.TWO_TO_FIVE, A.NONE, I.LOADED_DICE)
    assert jnp.all((dice == 4) | (dice == 5))
    assert .48 < jnp.mean(dice == 4) < .52
    _, linked = draw(keys, HitRule.TWO_TO_FIVE, A.SKILL_LINK, I.NONE)
    assert jnp.all(linked == 5)
    _, population = draw(keys, HitRule.POPULATION_BOMB, A.NONE, I.LOADED_DICE)
    assert jnp.min(population) == 4 and jnp.max(population) == 10
    _, fixed = draw(keys, HitRule.FIXED_THREE, A.SKILL_LINK, I.LOADED_DICE)
    assert jnp.all(fixed == 3)


@pytest.mark.jit
def test_multihit_jit_vmap_scan(neutral_type):
    """The hit loop composes with batch and sequential JAX transformations."""
    key, state = neutral_type
    # Small hits leave both sides alive across the scan.
    move = make_move('Bullet Seed').replace(base_power=jnp.array([5]))
    keys = jax.random.split(key, 2)
    states = jax.tree.map(lambda x: jnp.stack((x, x)), state)
    _, batch = jax.jit(jax.vmap(lambda k, s: resolve_multi_hit(k, s, 0, move)))(keys, states)
    assert jnp.all(batch.team.current_hp[:, 1, 0, 0] < states.team.current_hp[:, 1, 0, 0])
    def turn(carry, _):
        """Apply a move within a scanned sequence of decisions."""
        key, state = carry
        key, state = resolve_multi_hit(key, state, 0, move)
        return (key, state), state.active.current_hp[1, 0]
    (_, final), hp = jax.jit(lambda k, s: jax.lax.scan(turn, (k, s), None, length=2))(key, state)
    assert hp[1] < hp[0] < state.active.current_hp[1, 0]
    assert not final.events.overflow


@pytest.mark.jit
def test_finished_hit_lanes_match_scalar_state_and_keys(neutral_type):
    """Keep completed lanes unchanged while other lanes continue their hits."""
    key, state = neutral_type
    keys = jax.random.split(key, 4)
    players = jnp.array([0, 1, 0, 1], dtype=jnp.int32)
    moves = [
        make_move('Tackle'),
        make_move('Double Hit').replace(base_power=jnp.int32([2])),
        make_move('Triple Axel').replace(base_power=jnp.int32([2]), accuracy=jnp.float32([0.])),
        make_move('Surging Strikes').replace(base_power=jnp.int32([2])),
    ]
    states = stack([state] * len(moves))
    batched_moves = stack(moves)
    actual = jax.jit(jax.vmap(resolve_multi_hit))(keys, states, players, batched_moves)

    with jax.disable_jit():
        expected = stack([
            resolve_multi_hit(keys[lane], state, players[lane], move)
            for lane, move in enumerate(moves)
        ])

    for index, (result, reference) in enumerate(zip(jax.tree.leaves(actual), jax.tree.leaves(expected), strict=True)):
        if jax.dtypes.issubdtype(result.dtype, jax.dtypes.prng_key):
            result = jax.random.key_data(result)
            reference = jax.random.key_data(reference)
        if jnp.issubdtype(result.dtype, jnp.inexact):
            np.testing.assert_allclose(result, reference, rtol=1e-5, atol=1e-6, err_msg=f'leaf {index}')
        else:
            np.testing.assert_array_equal(result, reference, err_msg=f'leaf {index}')

    outcomes = actual[1].hit_results.data[..., 4]
    assert jnp.array_equal(jnp.sum(outcomes == HitOutcome.HIT, axis=-1), jnp.array([1, 2, 1, 3]))
    assert outcomes[2, 1] == HitOutcome.MISS
