"""Batched secondary odds and lowering regression coverage."""
import jax
import jax.numpy as jnp
import pytest

from ninjax.enums.abilities import AbilityEnum
from ninjax.enums.items import ItemEnum
from ninjax.enums.pokemon import StatEnum
from ninjax.moves.effects import _roll_exclusive_secondary, secondary_effects
from ninjax.teams.construction import make_move
from ninjax.tree import stack
from unit_tests.battle.test_battle import neutral_type


def _cumulative_roll(key, chances):
    """Express the exclusive intervals with cumulative probabilities."""
    ends = jnp.cumsum(chances / jnp.maximum(1., jnp.sum(chances)))
    starts = jnp.concatenate((jnp.zeros_like(ends[:1]), ends[:-1]))
    roll = jax.random.uniform(key)
    return (roll >= starts) & (roll < ends)


@pytest.mark.jit
def test_exclusive_secondary_vmap_intervals():
    """Keep identical rolls for empty, uncapped, and capped secondary slots."""
    chances = jnp.tile(jnp.array(((0., 0., 0.), (.1, 0., .4), (0., .6, .4),
                                 (.6, .3, .3), (.25, .75, .75))), (64, 1))
    keys = jax.random.split(jax.random.key(17), len(chances))
    roll = jax.jit(jax.vmap(_roll_exclusive_secondary))
    lowered = roll.lower(keys, chances)
    assert jnp.array_equal(lowered.compile()(keys, chances), jax.vmap(_cumulative_roll)(keys, chances))
    stablehlo = lowered.as_text()
    assert 'stablehlo.reduce(' not in stablehlo
    assert 'stablehlo.reduce_window' not in stablehlo


@pytest.mark.jit
def test_secondary_slots_preserve_order_and_keys_in_mixed_batch(neutral_type):
    """Apply successful slots in order while retaining item and confusion rolls."""
    key, state = neutral_type
    keys = jax.random.split(key, 4)
    move = make_move('Tackle')
    empty = move.secondaries

    item_team = state.team.replace(item=state.team.item.at[0, 0, 0].set(ItemEnum.KINGS_ROCK))
    item_state = state.replace(team=item_team)

    # At +5 Attack, +2 followed by -2 ends at +4 because the first is capped.
    boosts = state.boosts.replace(
        normal_boosts=state.boosts.normal_boosts.at[1, StatEnum.ATTACK].set(5))
    ordered_state = state.replace(boosts=boosts)
    ordered_stages = empty.stages.at[0, 0].set(2).at[2, 0].set(-2)
    ordered_move = move.replace(secondaries=empty.replace(
        probabilities=jnp.array([1., 0., 1.]), stages=ordered_stages))

    shield_team = state.team.replace(
        ability=state.team.ability.at[1, 0, 0].set(AbilityEnum.SHIELD_DUST))
    shield_state = state.replace(team=shield_team)
    shield_move = move.replace(secondaries=empty.replace(
        probabilities=jnp.array([0., 1., 0.]),
        stages=empty.stages.at[1, 0].set(-1),
        user_stages=empty.user_stages.at[1, 0].set(1)))

    confused_move = move.replace(secondaries=empty.replace(
        probabilities=jnp.array([0., 1., 0.]),
        confusion=empty.confusion.at[1].set(True)))
    states = stack([item_state, ordered_state, shield_state, state])
    moves = stack([move, ordered_move, shield_move, confused_move])
    apply = jax.jit(jax.vmap(secondary_effects, in_axes=(0, 0, None, 0)))
    actual_keys, result = apply(keys, states, jnp.int32(0), moves)

    first_keys = jax.vmap(lambda current: jax.random.split(current)[0])(keys)
    item_key, item_roll = jax.random.split(first_keys[0])
    confusion_key = jax.random.split(first_keys[3])[0]
    expected_keys = jnp.stack([jax.random.key_data(item_key), jax.random.key_data(first_keys[1]),
                               jax.random.key_data(first_keys[2]), jax.random.key_data(confusion_key)])
    assert jnp.array_equal(jax.random.key_data(actual_keys), expected_keys)
    assert result.volatile_status.flinched[0, 1, 0] == (jax.random.uniform(item_roll) < .1)
    assert result.boosts.normal_boosts[1, 1, StatEnum.ATTACK] == 4
    assert result.boosts.normal_boosts[2, 1, StatEnum.ATTACK] == 0
    assert result.boosts.normal_boosts[2, 0, StatEnum.ATTACK] == 1
    assert result.volatile_status.confusion_turns[3, 1, 0] >= 2
