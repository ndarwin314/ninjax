"""Magic Guard and the item-history abilities at their owning battle stages."""
import jax
import jax.numpy as jnp
import pytest

from ninjax.ability_effects import install_ability, suppress_ability
from ninjax.battle.field import step_field
from ninjax.battle.switching import reset_switch_effects
from ninjax.enums.abilities import AbilityEnum as A
from ninjax.enums.field import Weather, WeatherEnum
from ninjax.enums.items import ItemEnum as I
from ninjax.enums.pokemon import Status
from ninjax.moves.finalization import _struggle_recoil
from ninjax.moves.status import do_status_move
from ninjax.records.events import Cause, EventKind
from ninjax.side.hp_effects import take_damage_percent, take_damage_value
from ninjax.side.item_effects import (apply_flung_item, consume, force_eat_berry, remove_item, release_fling_item,
                                      run_berry_abilities, status_berry, swap_items, update_items)
from ninjax.side.queries import effective_speed
from ninjax.side.updates import update_active_fields
from ninjax.teams.construction import make_move
from unit_tests.battle.test_battle import neutral_type


@pytest.mark.parametrize('player', [0, 1])
def test_magic_guard_blocks_indirect_damage_and_keeps_direct_damage(neutral_type, player):
    """Magic Guard blocks damage at HP commit, including contact and status."""
    _, state = neutral_type
    state = update_active_fields(state, player, ability=jnp.array([A.MAGIC_GUARD]))
    before = state.current_hp[player, 0]
    for cause in (Cause.CONTACT, Cause.WEATHER, Cause.STATUS, Cause.SWITCH):
        out = take_damage_percent(state, player, 1 / 4, cause=cause)
        assert out.current_hp[player, 0] == before and out.events.count == state.events.count
    out = take_damage_value(state, player, jnp.array([20]), False, source=1-player)
    assert out.current_hp[player, 0] == before and out.events.count == state.events.count
    action = state.replace(event_context=state.event_context.replace(source=jnp.int32(1-player),
                                                                      cause=jnp.int32(Cause.MOVE)))
    hit = take_damage_value(action, player, jnp.array([20]), True, source=1-player)
    assert hit.current_hp[player, 0] == before - 20
    assert jnp.any(hit.events.valid & (hit.events.kind == EventKind.HP) & (hit.events.source == 1-player))
    suppressed, _ = suppress_ability(state, player)
    out = take_damage_percent(suppressed, player, 1 / 4, cause=Cause.STATUS)
    assert out.current_hp[player, 0] < before


def test_magic_guard_pays_direct_costs(neutral_type):
    """Substitute and Struggle continue paying their direct HP costs."""
    key, state = neutral_type
    state = update_active_fields(state, 0, ability=jnp.array([A.MAGIC_GUARD]))
    before = state.current_hp[0, 0]
    with jax.disable_jit():
        _, substitute = do_status_move(key, state, 0, make_move('Substitute'), 0, 0)
        recoil = _struggle_recoil(state, player=0)
    assert substitute.current_hp[0, 0] < before and substitute.volatile_status.substitute_hp[0, 0] > 0
    assert recoil.current_hp[0, 0] < before
    assert jnp.any(recoil.events.valid & (recoil.events.kind == EventKind.HP) & (recoil.events.cause == Cause.RECOIL))


@pytest.mark.parametrize('mode', ['consume', 'remove', 'fling', 'swap'])
def test_unburden_latches_use_or_take_and_resets_on_departure(neutral_type, mode):
    """Every validated loss gets the same Speed boost while the holder is empty."""
    _, state = neutral_type
    state = update_active_fields(state, 0, ability=jnp.array([A.UNBURDEN]), item=jnp.array([I.LEFTOVERS]))
    speed = state.effective_speeds[0]
    if mode == 'consume':
        out = consume(state, 0)
    elif mode == 'remove':
        out, _ = remove_item(state, 0, 1)
    elif mode == 'fling':
        out = release_fling_item(state, 0, I.LEFTOVERS)
    else:
        out, _ = swap_items(state, 0, 1)
    assert out.effective_speeds[0] == effective_speed(out, 0, WeatherEnum.NONE) == 2 * speed
    assert reset_switch_effects(out, 0).effective_speeds[0] == speed
    assert install_ability(out, 0, A.NONE).effective_speeds[0] == speed


def test_unburden_distinguishes_empty_received_and_suppressed_slots(neutral_type):
    """Gas pauses an existing boost and prevents new activation during item loss."""
    _, state = neutral_type
    state = update_active_fields(state, 0, ability=jnp.array([A.UNBURDEN]))
    base = state.effective_speeds[0]
    held = update_active_fields(state, 0, item=jnp.array([I.SITRUS_BERRY]))
    used = consume(held, 0)
    received = update_active_fields(used, 0, item=jnp.array([I.SITRUS_BERRY])).replace(magic_room_duration=jnp.int32(5))
    assert received.effective_speeds[0] == base
    gas = update_active_fields(used, 1, ability=jnp.array([A.NEUTRALIZING_GAS]))
    assert gas.effective_speeds[0] == base
    assert update_active_fields(gas, 1, ability=jnp.array([A.NONE])).effective_speeds[0] == 2 * base
    lost_under_gas = consume(update_active_fields(held, 1, ability=jnp.array([A.NEUTRALIZING_GAS])), 0)
    assert update_active_fields(lost_under_gas, 1, ability=jnp.array([A.NONE])).effective_speeds[0] == base


def test_harvest_restores_sun_berry_before_item_update(neutral_type):
    """Harvest uses the active slot's consumption history and restores only a berry."""
    key, state = neutral_type
    state = update_active_fields(state, 1, ability=jnp.array([A.HARVEST]), item=jnp.array([I.LUM_BERRY]))
    state = consume(state, 1).replace(weather=Weather(WeatherEnum.SUN, 4))
    state = update_active_fields(state, 1, status=jnp.array([Status.BURN]))
    next_key, out = run_berry_abilities(key, state, jnp.arange(2))
    assert jnp.array_equal(key, next_key)
    assert out.active_field('item', 1)[0] == I.LUM_BERRY and out.consumed_items[1, 0] == I.NONE
    assert out.active_field('status', 1)[0] == Status.BURN
    out = update_items(out)
    assert out.active_field('status', 1)[0] == Status.NONE and out.consumed_items[1, 0] == I.LUM_BERRY
    nonberry = state.replace(consumed_items=state.consumed_items.at[1, 0].set(I.LEFTOVERS))
    _, out = run_berry_abilities(key, nonberry, jnp.arange(2))
    assert out.active_field('item', 1)[0] == I.NONE


def test_cud_chew_replays_without_removing_item_and_ignores_unnerve(neutral_type):
    """A replay waits for the next residual and directly clears status."""
    key, state = neutral_type
    state = update_active_fields(state, 0, ability=jnp.array([A.CUD_CHEW]), item=jnp.array([I.LUM_BERRY]),
                                 status=jnp.array([Status.BURN]))
    state = status_berry(state, 0)
    key, state = run_berry_abilities(key, state, jnp.arange(2))
    assert state.volatile_status.ability_state.cud_chew_turns[0, 0] == 1
    state = update_active_fields(state, 1, ability=jnp.array([A.UNNERVE]))
    state = update_active_fields(state, 0, item=jnp.array([I.LEFTOVERS]), status=jnp.array([Status.BURN]))
    _, out = run_berry_abilities(key, state, jnp.arange(2))
    assert out.active_field('status', 0)[0] == Status.NONE and out.active_field('item', 0)[0] == I.LEFTOVERS
    assert out.volatile_status.ability_state.cud_chew_turns[0, 0] == 0


def test_cud_chew_remembers_both_fling_participants(neutral_type):
    """Fling schedules the thrower and the direct recipient independently."""
    _, state = neutral_type
    state = update_active_fields(state, 0, ability=jnp.array([A.CUD_CHEW]), item=jnp.array([I.LUM_BERRY]))
    state = update_active_fields(state, 1, ability=jnp.array([A.CUD_CHEW]), status=jnp.array([Status.POISON]))
    state = apply_flung_item(release_fling_item(state, 0, I.LUM_BERRY), 1, I.LUM_BERRY)
    assert list(state.volatile_status.ability_state.cud_chew_item[:, 0]) == [I.LUM_BERRY, I.LUM_BERRY]
    assert state.active_field('status', 1)[0] == Status.NONE


def test_cud_chew_residual_eating_replays_next_turn(neutral_type):
    """An old-enough Sitrus from weather damage repeats in the next residual."""
    key, state = neutral_type
    max_hp = state.active_stats(0)[0]
    state = update_active_fields(state, 0, ability=jnp.array([A.CUD_CHEW]), item=jnp.array([I.SITRUS_BERRY]),
                                 current_hp=jnp.reshape(max_hp // 2 + 1, (1,)))
    state = state.replace(weather=Weather(WeatherEnum.SANDSTORM, 3))
    with jax.disable_jit():
        key, state = step_field(key, state)
        before_replay = state.current_hp[0, 0]
        _, out = step_field(key, state)
    assert state.active_field('item', 0)[0] == I.NONE
    assert out.current_hp[0, 0] > before_replay


def test_cud_chew_memory_clears_on_switch_and_ability_change(neutral_type):
    """A fresh holder has no stored berry to replay."""
    _, state = neutral_type
    state = update_active_fields(state, 0, ability=jnp.array([A.CUD_CHEW]), item=jnp.array([I.LUM_BERRY]))
    state = force_eat_berry(state, 0)
    assert state.volatile_status.ability_state.cud_chew_turns[0, 0] == 2
    assert reset_switch_effects(state, 0).volatile_status.ability_state.cud_chew_turns[0, 0] == 0
    assert install_ability(state, 0, A.NONE).volatile_status.ability_state.cud_chew_turns[0, 0] == 0
