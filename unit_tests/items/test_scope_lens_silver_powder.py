"""Silver Powder and Scope Lens battle mechanics."""
import jax
import jax.numpy as jnp
import pytest

from ninjax.calculations.damage import compute_base_power, critical_hit_chance
from ninjax.enums.abilities import AbilityEnum as A
from ninjax.enums.items import ItemEnum as I
from ninjax.enums.pokemon import Type
from ninjax.moves.delayed import _impact
from ninjax.moves.hit_resolution import resolve_damaging_hit
from ninjax.moves.properties import effective_move
from ninjax.records.events import EventKind
from ninjax.side.item_effects import remove_item
from ninjax.side.updates import update_active_fields
from ninjax.teams.construction import make_move
from unit_tests.battle.test_battle import neutral_type
from unit_tests.reference.test_curated_moves import equip_move


power = jax.jit(compute_base_power)
critical_chance = jax.jit(critical_hit_chance)
hit = jax.jit(resolve_damaging_hit)
impact = jax.jit(_impact)


def ratio_key(delayed=False):
    """Choose a key that distinguishes the base ratio from Scope Lens's ratio."""
    for seed in range(1000):
        key = jax.random.key(seed)
        roll_key = jax.random.split(key, 4 if delayed else 3)[2 if delayed else 1]
        roll = float(jax.random.uniform(roll_key))
        if 1 / 24 <= roll < 1 / 8:
            return key
    raise AssertionError('No critical-ratio probe key found')


@pytest.mark.parametrize('move_name,expected', [('Bug Buzz', 108), ('Thunderbolt', 90)])
def test_silver_powder_applies_only_to_bug(neutral_type, move_name, expected):
    """The held item applies the 4915/4096 factor only to Bug-type attacks."""
    _, state = neutral_type
    user = state.active[0].replace(item=jnp.array([I.SILVER_POWDER]))
    result = power(user, state.active[1], make_move(move_name), state.terrain)
    assert result[0] == expected


def test_silver_powder_uses_converted_type_and_item_suppression(neutral_type):
    """Normalize changes the move's type before item power is calculated."""
    _, state = neutral_type
    state = update_active_fields(state, 0, ability=jnp.array([A.NORMALIZE]), item=jnp.array([I.SILVER_POWDER]))
    converted = effective_move(state, 0, make_move('Bug Buzz'))
    assert converted.type[0] == Type.NORMAL
    assert power(state.active[0], state.active[1], converted, state.terrain)[0] == 108  # Normalize itself boosts power.
    ordinary = update_active_fields(state, 0, ability=jnp.array([A.NONE]))
    move = make_move('Bug Buzz')
    assert power(ordinary.active[0], ordinary.active[1], move, ordinary.terrain, item_suppressed=True)[0] == 90
    klutz = update_active_fields(ordinary, 0, ability=jnp.array([A.KLUTZ]))
    assert power(klutz.active[0], klutz.active[1], move, klutz.terrain)[0] == 90
    removed, success = remove_item(ordinary, 0, 1)
    assert success
    assert power(removed.active[0], removed.active[1], move, removed.terrain)[0] == 90


def test_silver_powder_stacks_with_technician(neutral_type):
    """The held-item factor chains after Technician with fixed-point rounding."""
    _, state = neutral_type
    user = state.active[0].replace(ability=jnp.array([A.TECHNICIAN]), item=jnp.array([I.SILVER_POWDER]))
    assert power(user, state.active[1], make_move('Struggle Bug'), state.terrain)[0] == 90


def test_scope_lens_critical_stage_stacking_and_cap():
    """Item, Focus Energy, high-crit move and Super Luck share one clamped stage."""
    tackle, slash = make_move('Tackle'), make_move('Slash')
    assert jnp.isclose(critical_chance(tackle, A.NONE, I.NONE, False, False)[0], 1 / 24)
    assert jnp.isclose(critical_chance(tackle, A.NONE, I.SCOPE_LENS, False, False)[0], 1 / 8)
    assert jnp.isclose(critical_chance(slash, A.NONE, I.SCOPE_LENS, False, False)[0], 1 / 2)
    assert critical_chance(slash, A.SUPER_LUCK, I.SCOPE_LENS, True, False)[0] == 1


@pytest.mark.parametrize('attacker', [0, 1])
def test_scope_lens_direct_critical_and_battle_armor(neutral_type, attacker):
    """The real hit pipeline uses the held item and preserves critical immunity."""
    _, state = neutral_type
    target = 1-attacker
    state = equip_move(state, 'Tackle', attacker)
    state = update_active_fields(state, attacker, item=jnp.array([I.SCOPE_LENS]))
    key = ratio_key()
    _, out, _, _ = hit(key, state, jnp.int32(attacker), make_move('Tackle'))
    assert jnp.any(out.events.valid & (out.events.kind == EventKind.CRITICAL))
    suppressed = state.replace(magic_room_duration=jnp.int32(3))
    _, out, _, _ = hit(key, suppressed, jnp.int32(attacker), make_move('Tackle'))
    assert not jnp.any(out.events.valid & (out.events.kind == EventKind.CRITICAL))
    _, out, _, _ = hit(key, state, jnp.int32(attacker), make_move('Wicked Blow'))
    assert jnp.any(out.events.valid & (out.events.kind == EventKind.CRITICAL))
    armored = update_active_fields(state, target, ability=jnp.array([A.BATTLE_ARMOR]))
    _, out, _, _ = hit(key, armored, jnp.int32(attacker), make_move('Wicked Blow'))
    assert not jnp.any(out.events.valid & (out.events.kind == EventKind.CRITICAL))


@pytest.mark.parametrize('switched,replacement_scope', [(False, False), (True, False), (True, True)])
def test_scope_lens_delayed_attack_uses_live_caster_item(neutral_type, switched, replacement_scope):
    """Neither a benched caster nor its replacement contributes a held item."""
    _, state = neutral_type
    state = update_active_fields(state, 0, item=jnp.array([I.SCOPE_LENS]))
    baseline = update_active_fields(state, 0, item=jnp.array([I.NONE]))
    if switched:
        state = state.replace(active_index=state.active_index.at[0, 0].set(1))
        baseline = baseline.replace(active_index=baseline.active_index.at[0, 0].set(1))
        assert state.active_field('species', 0)[0] == state.team.species[0, 0, 0]
        if replacement_scope:
            state = update_active_fields(state, 0, item=jnp.array([I.SCOPE_LENS]))
            baseline = update_active_fields(baseline, 0, item=jnp.array([I.SCOPE_LENS]))
    key = ratio_key(delayed=True)
    _, boosted = impact(key, state, jnp.int32(1), jnp.int32(0), jnp.int32(248))
    _, plain = impact(key, baseline, jnp.int32(1), jnp.int32(0), jnp.int32(248))
    if switched:
        assert boosted.hit_results[0].damage == plain.hit_results[0].damage
    else:
        assert boosted.hit_results[0].damage > plain.hit_results[0].damage
