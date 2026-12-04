"""Checkpoint transformations for the shared final-damage pipeline."""
from functools import partial

import jax
import jax.numpy as jnp
import pytest

from ninjax.calculations.damage import compute_damage_multipliers, critical_hit_chance
from ninjax.enums.abilities import AbilityEnum as A
from ninjax.enums.field import WeatherEnum as W
from ninjax.enums.items import ItemEnum as I
from ninjax.enums.pokemon import StatEnum
from ninjax.side.queries import stat_modifier
from ninjax.side.updates import update_active_fields
from ninjax.teams.construction import make_move
from ninjax.tree import stack
from unit_tests.test_battle import neutral_type


def scan_damage(carry, damage, *, attacker, defender, move):
    """Calculate an independent hit without changing the scan carry."""
    return carry, compute_damage_multipliers(attacker, defender, W.NONE, move,
        damage, False, 1., screen=True)


@pytest.mark.jit
def test_damage_chain_under_vmap_and_scan(neutral_type):
    """Stacked screen, Multiscale and Life Orb retain reference integer results."""
    _, state = neutral_type
    attacker = state.active[0].replace(item=jnp.array([I.LIFE_ORB]))
    defender = state.active[1].replace(ability=jnp.array([A.MULTISCALE]))
    move = make_move('Tackle')
    damage = jnp.array([[3], [41], [101]], jnp.int32)
    # Pinned Showdown probes for these three inputs return 1, 13 and 33.
    expected = jnp.array([[1], [13], [33]], jnp.int32)
    calculate = partial(compute_damage_multipliers, is_crit=False,
                        damage_roll=1., screen=True)
    mapped = jax.jit(jax.vmap(calculate, in_axes=(None, None, None, None, 0)))(
        attacker, defender, W.NONE, move, damage)
    scan_step = partial(scan_damage, attacker=attacker, defender=defender, move=move)
    _, scanned = jax.jit(partial(jax.lax.scan, scan_step))(jnp.int32(0), damage)
    assert jnp.array_equal(mapped, expected)
    assert jnp.array_equal(scanned, expected)


def scan_item_modifiers(state, magic_room, *, move):
    """Evaluate each hit-time item policy against the current field."""
    state = state.replace(magic_room_duration=magic_room)
    defense = stat_modifier(state, 1, StatEnum.DEFENSE, W.NONE)
    critical = critical_hit_chance(move, state.ability[0], state.effective_item(0), False, False)[0]
    return state, (defense, critical)


def _evaluate_item_modifiers(state, *, move):
    """Collect modifiers before, during, and after Magic Room."""
    modes = jnp.array([0, 2, 0], jnp.int32)
    _, result = jax.lax.scan(partial(scan_item_modifiers, move=move), state, modes)
    return result


@pytest.mark.jit
def test_held_defense_and_critical_modifiers_under_vmap_and_scan(neutral_type):
    """Form eligibility and functional Scope Lens survive traced item suppression."""
    _, state = neutral_type
    state = update_active_fields(state, 0, item=jnp.array([I.SCOPE_LENS]))
    state = update_active_fields(state, 1, item=jnp.array([I.EVIOLITE]), species=jnp.array([550]))
    eligible = update_active_fields(state, 1, eviolite_eligible=jnp.array([1]))
    batch = stack([eligible, state])
    evaluate = jax.jit(jax.vmap(partial(_evaluate_item_modifiers, move=make_move('Tackle'))))
    defense, critical = evaluate(batch)
    assert jnp.array_equal(defense, jnp.array([[6144, 4096, 6144], [4096, 4096, 4096]]))
    assert jnp.allclose(critical, jnp.array([[1/8, 1/24, 1/8], [1/8, 1/24, 1/8]]))
