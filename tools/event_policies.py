"""Batched action policies for the event utilization study."""
import jax
import jax.numpy as jnp

from ninjax.battle.types import BattleAction, Transformation
from ninjax.enums.moves import MoveType

POLICIES = ('uniform', 'damage', 'switch', 'status', 'mixed')


def _sample(key, mask):
    """Choose uniformly from a nonempty mask."""
    return jax.random.categorical(key, jnp.where(mask, 0., -jnp.inf)).astype(jnp.int32)


def _choose_player(key, policy, legal, tera, status, power):
    """Sample one player's legal action and its optional transformation."""
    keys = jax.random.split(key, 7)
    moves = legal[:5]
    switches = legal[8:14]
    has_moves = jnp.any(moves)
    has_switches = jnp.any(switches)
    switch_rate = jnp.array([0., .05, .7, .05, .15])[policy]
    select_switch = has_switches & (jax.random.uniform(keys[0]) < switch_rate)
    prefer_status = (policy == 3) | ((policy == 4) & (jax.random.uniform(keys[1]) < .3))
    matching = moves[:4] & (status == prefer_status)
    best = jnp.max(jnp.where(matching, power, -1))
    matching &= prefer_status | (power == best)
    preferred = jnp.concatenate((matching, jnp.array([False])))
    explore = (jax.random.uniform(keys[2]) < .1) | ~jnp.any(preferred)
    chosen_moves = jnp.where(explore | moves[4] | (policy == 2), moves, preferred)
    move = _sample(keys[3], chosen_moves)
    switch = 8 + _sample(keys[4], switches)
    fallback = _sample(keys[5], legal)
    selected = jnp.where(has_moves, jnp.where(select_switch, switch, move), fallback)
    selected = jnp.where(policy == 0, fallback, selected)
    transform = tera[selected] & (jax.random.uniform(keys[6]) < .1)
    return selected, transform


def _choose_lane(key, policy, state, legal, tera):
    """Select both players' actions in one battle lane."""
    keys = jax.random.split(key, 2)
    status = state.battle.active_move_field('move_type')[..., 0] == MoveType.STATUS
    power = state.battle.active_move_field('base_power')[..., 0]
    return jax.vmap(_choose_player, in_axes=(0, None, 0, 0, 0, 0))(
        keys, policy, legal, tera, status, power)


def choose_actions(keys, policy_ids, states, legal, tera):
    """Return batched BattleAction values for per-lane keys and policy IDs."""
    selected, transform = jax.vmap(_choose_lane)(keys, policy_ids, states, legal, tera)
    return BattleAction.from_legacy(selected).replace(
        transformation=transform.astype(jnp.int32) * int(Transformation.TERA))
