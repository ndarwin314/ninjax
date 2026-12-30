"""Environment transformation checks for the extracted side-state package."""
from functools import partial

import jax
import jax.numpy as jnp
import pytest

from ninjax.battle.environment import Battle
from ninjax.battle.types import BattleParams
from ninjax.enums.abilities import AbilityEnum as A
from ninjax.enums.field import Weather, WeatherEnum
from ninjax.enums.items import ItemEnum as I
from ninjax.side.item_effects import consume, run_berry_abilities
from ninjax.side.updates import update_active_fields
from ninjax.tree import stack
from unit_tests.battle.test_battle import neutral_type


def _step_episode(episode, unused, *, env):
    """Carry the extracted state through one simultaneous move decision."""
    next_episode, timestep = env.step(episode, jnp.zeros(2, jnp.int32))
    return next_episode, timestep.observation


def _rollout(key, *, env):
    """Reset and scan an episode using module-level callbacks."""
    episode, _ = env.reset(key)
    final, observations = jax.lax.scan(
        partial(_step_episode, env=env), episode, None, length=2,
    )
    # Keep the full state in the scan carry, but inspect array outputs rather
    # than rebuilding Pokémon constructors from eval_shape metadata leaves.
    return final.battle.team.current_hp, observations


@pytest.mark.jit
def test_side_state_reset_compiles_and_batches(neutral_type):
    """State factories create correctly shaped leaves under compiled resets."""
    key, state = neutral_type
    env = Battle(state.team, BattleParams(max_steps_in_episode=1))
    episodes, timesteps = jax.jit(jax.vmap(env.reset))(jax.random.split(key, 2))
    battle = episodes.battle
    assert battle.team.current_hp.shape == (2, 2, 6, 1)
    assert battle.hazards.spikes.shape == (2, 2, 1)
    assert battle.pending_faints.pending.shape == (2, 2)
    assert battle.volatile_status.restrictions.heal_block_turns.shape == (2, 2, 1)
    assert jnp.all(battle.volatile_status.ability_state.ability_override == -1)
    assert not jnp.any(timesteps.last())


@pytest.mark.jit
def test_side_state_rollout_traces_under_jit_vmap_scan(neutral_type):
    """Trace full environment composition without compiling a large rollout."""
    key, state = neutral_type
    env = Battle(state.team, BattleParams(max_steps_in_episode=1))
    rollout = jax.jit(jax.vmap(partial(_rollout, env=env)))
    final_hp, observations = jax.eval_shape(rollout, jax.random.split(key, 2))
    assert final_hp.shape == (2, 2, 6, 1)
    assert observations.team['species'].shape == (2, 2, 2, 2, 6)


def _berry_residual_turn(carry, unused):
    """Carry berry history and the battle key through one residual checkpoint."""
    key, state = carry
    key, state = run_berry_abilities(key, state, jnp.arange(2))
    return (key, state.replace(berry_residual_passed=jnp.bool_(False))), None


def _two_berry_residuals(key, state):
    """Run the two phases needed to replay a Cud Chew berry."""
    (_, state), _ = jax.lax.scan(_berry_residual_turn, (key, state), None, length=2)
    return state.active_field('item')[0, 0], state.current_hp[0, 0]


@pytest.mark.jit
def test_berry_abilities_execute_under_vmap_and_scan(neutral_type):
    """Harvest and Cud Chew keep separate item history in a compiled batch."""
    key, state = neutral_type
    state = update_active_fields(state, 0, item=jnp.array([I.SITRUS_BERRY]), current_hp=jnp.array([100]))
    state = state.replace(weather=Weather(WeatherEnum.SUN, 4))
    harvest = consume(update_active_fields(state, 0, ability=jnp.array([A.HARVEST])), 0)
    cud_chew = consume(update_active_fields(state, 0, ability=jnp.array([A.CUD_CHEW])), 0)
    items, hp = jax.jit(jax.vmap(_two_berry_residuals))(jax.random.split(key, 2), stack([harvest, cud_chew]))
    assert list(items) == [I.SITRUS_BERRY, I.NONE]
    assert list(hp) == [100, 100 + state.active_stats(0)[0] // 4]
