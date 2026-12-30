"""Eviolite eligibility, construction and defensive stat modifiers."""
from dataclasses import replace

import jax
import jax.numpy as jnp
import pytest

from ninjax.calculations.modifiers import apply_modifier
from ninjax.enums.abilities import AbilityEnum as A
from ninjax.enums.field import WeatherEnum as W
from ninjax.enums.items import ItemEnum as I
from ninjax.enums.pokemon import StatEnum as S, Status
from ninjax.moves.hit_resolution import resolve_damaging_hit
from ninjax.side.item_effects import remove_item
from ninjax.side.property_effects import transform
from ninjax.side.queries import chain_defense_ability, stat_modifier
from ninjax.side.updates import update_active_fields
from ninjax.teams.construction import make_move
from ninjax.teams.curated import load_sets, make_sandbox_pool
from unit_tests.battle.test_battle import neutral_type


stat_factor = jax.jit(stat_modifier, static_argnames=('eviolite',))
hit = jax.jit(resolve_damaging_hit)


def test_eviolite_projects_form_specific_eligibility():
    """Basculin forms share a number but only White-Striped can evolve."""
    template = load_sets()[0]
    species = ['Basculin', 'Basculin-White-Striped', 'Scyther', 'Scizor', 'Chansey', 'Blissey']
    pool, _ = make_sandbox_pool([replace(template, species=name) for name in species])
    assert pool.species[0, 0] == pool.species[1, 0]
    assert jnp.array_equal(pool.eviolite_eligible[:, 0], jnp.array([0, 1, 1, 0, 1, 0]))


@pytest.mark.parametrize('player', [0, 1])
def test_eviolite_affects_only_defenses_and_respects_override(neutral_type, player):
    """Both defensive stats use the form field and unrelated stats stay unchanged."""
    _, state = neutral_type
    state = update_active_fields(state, player, species=jnp.array([550]),
                                 eviolite_eligible=jnp.array([1]), item=jnp.array([I.EVIOLITE]))
    stats = jnp.array([S.ATTACK, S.DEFENSE, S.SPECIAL_ATTACK, S.SPECIAL_DEFENSE, S.SPEED])
    assert jnp.array_equal(stat_factor(state, player, stats, W.NONE), jnp.array([4096, 6144, 4096, 6144, 4096]))
    state = update_active_fields(state, player, eviolite_eligible=jnp.array([0]))
    assert stat_factor(state, player, S.DEFENSE, W.NONE) == 4096


def test_eviolite_defaults_for_legacy_species_and_can_be_suppressed(neutral_type):
    """Legacy species IDs fall back to their base form, with explicit metadata winning."""
    _, state = neutral_type
    state = update_active_fields(state, 0, species=jnp.array([113]), item=jnp.array([I.EVIOLITE]))
    assert state.active[0].replace(eviolite_eligible=None).eviolite_eligible[0] == -1
    assert stat_factor(state, 0, S.DEFENSE, W.NONE) == 6144
    suppressed = update_active_fields(state, 0, ability=jnp.array([A.KLUTZ]))
    assert stat_factor(suppressed, 0, S.DEFENSE, W.NONE) == 4096
    magic_room = state.replace(magic_room_duration=jnp.int32(5))
    assert stat_factor(magic_room, 0, S.DEFENSE, W.NONE) == 4096
    removed, success = remove_item(state, 0, 1)
    assert success and stat_factor(removed, 0, S.DEFENSE, W.NONE) == 4096
    state = update_active_fields(state, 0, species=jnp.array([550]))
    assert stat_factor(state, 0, S.DEFENSE, W.NONE) == 4096


def test_eviolite_uses_original_species_after_transform(neutral_type):
    """Transform copies combat identity while Eviolite keeps the holder's base species."""
    _, state = neutral_type
    state = update_active_fields(state, 0, species=jnp.array([113]), eviolite_eligible=jnp.array([1]),
                                 item=jnp.array([I.EVIOLITE]))
    state = update_active_fields(state, 1, species=jnp.array([242]), eviolite_eligible=jnp.array([0]))
    out, applied = jax.jit(transform)(state, jnp.int32(0))
    assert applied and out.volatile_status.transformed[0, 0]
    assert stat_factor(out, 0, S.DEFENSE, W.NONE) == 6144


def test_eviolite_chains_with_marvel_scale(neutral_type):
    """Ability and item factors share the fixed-point modifier chain."""
    _, state = neutral_type
    state = update_active_fields(state, 0, species=jnp.array([113]), item=jnp.array([I.EVIOLITE]),
                                 ability=jnp.array([A.MARVEL_SCALE]), status=jnp.array([Status.POISON]))
    item_factor = stat_factor(state, 0, S.DEFENSE, W.NONE)
    combined = chain_defense_ability(item_factor, A.MARVEL_SCALE, Status.POISON, S.DEFENSE)
    assert combined == 9216
    assert apply_modifier(101, combined) == 227


@pytest.mark.parametrize('move', ['Tackle', 'Psyshock', 'Body Press'])
def test_eviolite_reduces_target_damage(neutral_type, move):
    """Direct hits use the item for the selected target-defense event."""
    key, state = neutral_type
    state = update_active_fields(state, 1, species=jnp.array([113]), item=jnp.array([I.EVIOLITE]))
    _, _, reduced, _ = hit(key, state, jnp.int32(0), make_move(move))
    plain = update_active_fields(state, 1, item=jnp.array([I.NONE]))
    _, _, normal, _ = hit(key, plain, jnp.int32(0), make_move(move))
    assert reduced[0] < normal[0]


def test_eviolite_does_not_boost_body_press_offense(neutral_type):
    """Body Press uses Defense as its raw stat but fires ModifyAtk, not ModifyDef."""
    key, state = neutral_type
    state = update_active_fields(state, 0, species=jnp.array([113]), item=jnp.array([I.EVIOLITE]))
    _, _, with_item, _ = hit(key, state, jnp.int32(0), make_move('Body Press'))
    plain = update_active_fields(state, 0, item=jnp.array([I.NONE]))
    _, _, without, _ = hit(key, plain, jnp.int32(0), make_move('Body Press'))
    assert with_item[0] == without[0]
