"""Order residual phases, tick timers and resolve end-of-turn faints."""

import chex
import jax.lax
import jax.numpy as jnp
from jax import lax, random

from ninjax.battle.residuals import (
    ResidualHPGroup,
    residual_speed_order,
    run_hp_residual_group,
    leftovers,
    residual_abilities,
    residual_orbs,
    step_moody,
    step_side_conditions,
)
from ninjax.enums.field import Terrain, Weather
from ninjax.records.events import Cause, EventBuffer
from ninjax.moves.delayed import resolve_delayed_attacks
from ninjax.restrictions import tick_hit_restrictions
from ninjax.side.faint_effects import direct_faint, resolve_faints
from ninjax.side.form_effects import reactive_form_update
from ninjax.side.item_effects import refresh_paradox, run_berry_abilities, update_items
from ninjax.side.property_effects import toggle_hunger_form
from ninjax.side.residual_conditions import tick_syrup_bomb, tick_yawn
from ninjax.side.state import BattleState, BattleWithWriter
from ninjax.side.trapping import tick_binding


def _perish_faint(state, player):
    """Faint an active Pokémon whose Perish Song counter reached zero."""
    return direct_faint(state, player, -1, Cause.PERISH)


def _unchanged_player_state(state, player):
    """Keep the state when this player has no expiring counter."""
    return state


def _perish_residual(key, state):
    """Queue the order-24 Perish Song faints in Speed order."""
    speeds = state.effective_speeds
    effective = jnp.where(state.trick_room_duration > 0, -speeds, speeds)
    key, tie_key = random.split(key)
    slowest = jnp.where(effective[0] == effective[1], random.randint(tie_key, (), 0, 2), jnp.argmin(effective))
    expiring = state.perish_turns[:, 0] == 1
    for player in (1 - slowest, slowest):
        state = lax.cond(expiring[player], _perish_faint, _unchanged_player_state, state, player)
    state = state.replace(perish_turns=jnp.maximum(0, state.perish_turns - 1))
    return key, resolve_faints(state)


def _before_status(key, state, order):
    """Run order-five status cures and Leftovers before poison and burn."""
    key, state = residual_abilities(key, state, speed_boost=False, order=order)
    return key, leftovers(state, order)


def _skip_ordered_group(key, state, order):
    """Skip a residual group after a terminal checkpoint."""
    return key, state


def _late_residuals(key, state, order):
    """Run order-28 abilities, followed by status orbs and item updates."""
    key, state = step_moody(key, state, order)
    key, state = residual_abilities(key, state, status_cures=False, order=order)
    key, state = run_berry_abilities(key, state, order)
    state = run_hp_residual_group(state, order, ResidualHPGroup.AFTER_BERRY_ABILITIES)
    return lax.cond(state.winner < 0, _finish_residual_items,
                    _skip_ordered_group, key, state, order)


def _finish_residual_items(key, state, order):
    """Run late status orbs and then update held items."""
    key, state = residual_orbs(key, state, order)
    return key, update_items(state)


def _skip_residual_effects(key, state):
    """Keep a finished battle at the residual checkpoint that ended it."""
    return key, state


def step_field(
    key: chex.PRNGKey,
    state: BattleWithWriter,
) -> tuple[jax.Array, BattleWithWriter]:
    """Run the residual schedule, resolving faints between HP phases."""
    order = residual_speed_order(state)
    key, state = resolve_delayed_attacks(key, state, order)
    # A delayed hit can create terrain before its ordinary residual tick.
    weather_duration = jnp.maximum(state.weather.duration - 1, 0)
    new_weather = jnp.where(weather_duration > 0, state.weather.weather, 0)
    terrain_duration = jnp.maximum(state.terrain.duration - 1, 0)
    new_terrain = jnp.where(terrain_duration > 0, state.terrain.terrain, 0)

    key, state = step_side_conditions(key, state)
    state = run_hp_residual_group(state, order, ResidualHPGroup.BEFORE_CURES)
    key, state = lax.cond(state.winner < 0, _before_status, _skip_ordered_group, key, state, order)
    state = run_hp_residual_group(state, order, ResidualHPGroup.AFTER_CURES)
    state = run_hp_residual_group(tick_binding(state), order, ResidualHPGroup.AFTER_BINDING_TICK)
    state = lax.cond(state.winner < 0, tick_syrup_bomb, _keep_hit_restrictions, state, order)
    state = lax.cond(state.winner < 0, tick_hit_restrictions, _keep_hit_restrictions, state, order)
    key, state = lax.cond(state.winner < 0, tick_yawn, _skip_ordered_group, key, state, order)
    key, state = lax.cond(state.winner < 0, _perish_residual, _skip_residual_effects, key, state)
    key, state = lax.cond(state.winner < 0, _late_residuals, _skip_ordered_group, key, state, order)

    wish = state.slot_residuals
    wish_turns = jnp.maximum(wish.wish_turns - 1, 0)
    state = state.replace(
        turn_number=state.turn_number + 1,
        berry_residual_passed=jnp.bool_(False),
        weather=Weather(new_weather, weather_duration),
        terrain=Terrain(new_terrain, terrain_duration),
        trick_room_duration=jnp.maximum(state.trick_room_duration - 1, 0),
        gravity_duration=jnp.maximum(state.gravity_duration - 1, 0),
        magic_room_duration=jnp.maximum(state.magic_room_duration - 1, 0),
        wonder_room_duration=jnp.maximum(state.wonder_room_duration - 1, 0),
        fairy_lock_turns=jnp.maximum(state.fairy_lock_turns - 1, 0),
        slot_residuals=wish.replace(wish_turns=wish_turns, wish_hp=jnp.where(wish_turns > 0, wish.wish_hp, 0)),
        volatile_status=state.volatile_status.replace(
            roost=jnp.zeros_like(state.volatile_status.roost),
            magnet_rise_turns=jnp.maximum(state.volatile_status.magnet_rise_turns - 1, 0),
            lock_on_target_slot=jnp.where(state.volatile_status.lock_on_turns > 1,
                                         state.volatile_status.lock_on_target_slot, -1),
            lock_on_turns=jnp.maximum(state.volatile_status.lock_on_turns - 1, 0),
            queued_move=state.volatile_status.queued_move.replace(
                preparation=jnp.zeros_like(state.volatile_status.queued_move.preparation),
                focus_lost=jnp.zeros_like(state.volatile_status.queued_move.focus_lost)),
            move_history=state.volatile_status.move_history.replace(
                previous_move_result=state.volatile_status.move_history.move_result,
                move_result=jnp.zeros_like(state.volatile_status.move_history.move_result))),
    )

    state = toggle_hunger_form(toggle_hunger_form(state, 0), 1)
    state = reactive_form_update(reactive_form_update(state, 0, False), 1, False)
    return key, refresh_paradox(state.replace(damage_history=state.damage_history.reset_turn()))


def step_field_with_writer(key, battle: BattleState, writer: EventBuffer) -> tuple[jax.Array, BattleState, EventBuffer]:
    """Resolve residuals with separate mechanics and event operands."""
    key, result = step_field(key, battle.with_writer(writer))
    core, events = result.split()
    return key, core, events


def _keep_hit_restrictions(state, order):
    """Preserve condition state once the battle is terminal."""
    return state
