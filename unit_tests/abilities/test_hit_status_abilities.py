"""Type, accuracy, stat and status cases for the hit reaction abilities."""
from dataclasses import replace

import jax
import jax.numpy as jnp
import pytest

from ninjax.ability_effects import start_ability, suppress_ability
from ninjax.battle.interruptions import before_move
from ninjax.battle.residuals import bad_dreams, residual_orbs
from ninjax.battle.switching import swap_out
from ninjax.enums.abilities import AbilityEnum as A
from ninjax.enums.field import Terrain, TerrainEnum
from ninjax.enums.items import ItemEnum as I
from ninjax.enums.pokemon import StatEnum, Status, Type
from ninjax.moves.properties import move_accuracy
from ninjax.moves.routing import move_not_drawn_in
from ninjax.records.hits import HitOutcome
from ninjax.side.residual_conditions import tick_yawn
from ninjax.side.stat_effects import stages
from ninjax.side.updates import update_active_fields
from ninjax.teams.construction import make_move
from ninjax.teams.curated import load_sets, make_ability_pool
from unit_tests.battle.test_battle import neutral_type
from unit_tests.reference.test_curated_moves import equip_move


@pytest.fixture(scope='module')
def hit():
    """Compile one ordinary hit path for the new mechanics."""
    return jax.jit(move_not_drawn_in)


@pytest.mark.parametrize('name,ability,other_type', [
    ('Tackle', A.SCRAPPY, Type.STEEL),
    ('Drain Punch', A.SCRAPPY, Type.FLYING),
    ('Tackle', A.MINDS_EYE, Type.STEEL),
    ('Drain Punch', A.MINDS_EYE, Type.FLYING),
])
def test_ghost_exception_preserves_other_type(neutral_type, hit, name, ability, other_type):
    """Early immunity and damage agree on the type matchup."""
    key, state = neutral_type
    ghost = equip_move(state, name)
    ghost = update_active_fields(ghost, 1, type_list=jnp.array([Type.GHOST, other_type]))
    _, immune = hit(key, ghost, 0, 0, 0)
    assert immune.hit_results[0].outcome == HitOutcome.IMMUNE

    ghost = update_active_fields(ghost, 0, ability=jnp.array([ability]))
    neutral_ghost = update_active_fields(ghost, 1, type_list=jnp.array([other_type, Type.NONE]))
    _, bypassed = hit(key, ghost, 0, 0, 0)
    _, single = hit(key, neutral_ghost, 0, 0, 0)
    assert single.hit_results[0].damage > 0
    assert bypassed.hit_results[0].damage == single.hit_results[0].damage


def test_ghost_exception_feeds_weakness_policy(neutral_type, hit):
    """A Fighting move can expose the Steel weakness on a Ghost dual type."""
    key, state = neutral_type
    state = equip_move(state, 'Drain Punch')
    state = update_active_fields(state, 0, ability=jnp.array([A.SCRAPPY]))
    state = update_active_fields(state, 1, type_list=jnp.array([Type.GHOST, Type.STEEL]),
                                 item=jnp.array([I.WEAKNESS_POLICY]))
    _, out = hit(key, state, 0, 0, 0)
    assert out.active_field('item', 1)[0] == I.NONE
    assert out.boosts.normal_boosts[1, StatEnum.ATTACK] == 2


@pytest.mark.parametrize('defender,source_item,landed', [
    (A.SOUNDPROOF, I.NONE, False),
    (A.NEUTRALIZING_GAS, I.NONE, False),
    (A.NEUTRALIZING_GAS, I.ABILITY_SHIELD, True),
])
def test_ghost_exception_respects_ability_checks(neutral_type, hit, defender, source_item, landed):
    """Independent sound immunity and source-side ability suppression still apply."""
    key, state = neutral_type
    state = equip_move(state, 'Hyper Voice')
    state = update_active_fields(state, 0, ability=jnp.array([A.MINDS_EYE]), item=jnp.array([source_item]))
    state = update_active_fields(state, 1, type_list=jnp.array([Type.GHOST, Type.NONE]), ability=jnp.array([defender]))
    _, out = hit(key, state, 0, 0, 0)
    assert bool(out.hit_results[0].damage > 0) == landed


def test_minds_eye_ignores_evasion_and_preserves_own_accuracy(neutral_type):
    """The user's accuracy stage remains relevant, including a self-inflicted drop."""
    _, state = neutral_type
    state = update_active_fields(state, 0, ability=jnp.array([A.MINDS_EYE]))
    state = stages(state, 0, 6, -2)
    state = stages(state, 1, 7, 6)
    assert state.boosts.acc_boosts[0, 0] == -2
    assert move_accuracy(state, 0, make_move('Tackle'))[0] == pytest.approx(.6)


@pytest.mark.parametrize('source,item,accuracy', [
    (A.NONE, I.NONE, 0), (A.TERAVOLT, I.NONE, -1), (A.TERAVOLT, I.ABILITY_SHIELD, 0),
])
def test_minds_eye_opposing_accuracy_drops(neutral_type, hit, source, item, accuracy):
    """Move-scoped bypass affects Mind's Eye's protection against accuracy drops."""
    key, state = neutral_type
    state = equip_move(state, 'Mud-Slap', 1)
    state = update_active_fields(state, 1, ability=jnp.array([source]))
    state = update_active_fields(state, 0, ability=jnp.array([A.MINDS_EYE]), item=jnp.array([item]))
    _, out = hit(key, state, 1, 0, 0)
    assert out.boosts.acc_boosts[0, 0] == accuracy


def test_intimidate_only_checks_scrappy(neutral_type):
    """Mind's Eye and Scrappy keep distinct entry protections."""
    _, state = neutral_type
    state = update_active_fields(state, 0, ability=jnp.array([A.INTIMIDATE]))
    for ability, attack in ((A.SCRAPPY, 0), (A.MINDS_EYE, -1)):
        candidate = update_active_fields(state, 1, ability=jnp.array([ability]))
        assert start_ability(candidate, 0, entering=True).boosts.normal_boosts[1, StatEnum.ATTACK] == attack


def test_comatose_status_and_sleep_checks(neutral_type, hit):
    """Sleep-like effects work alongside an empty major status and an awake turn."""
    key, state = neutral_type
    state = update_active_fields(state, 1, ability=jnp.array([A.COMATOSE]), current_hp=jnp.array([100]))
    revealed = start_ability(state, 1, entering=True)
    assert revealed.known_abilities[1, 0] == A.COMATOSE
    _, state, interrupted = before_move(key, state, 1)
    assert not interrupted and state.active_field('status', 1)[0] == Status.NONE
    for move in ('Hex', 'Dream Eater'):
        _, out = hit(key, equip_move(state, move), 0, 0, 0)
        assert out.hit_results[0].damage > 0 and out.active_field('status', 1)[0] == Status.NONE
    _, rested = hit(key, equip_move(state, 'Rest', 1), 1, 0, 0)
    assert rested.active_field('current_hp', 1)[0] == 100
    assert rested.hit_results[0].outcome == HitOutcome.FAILED
    dreams = update_active_fields(state, 0, ability=jnp.array([A.BAD_DREAMS]))
    assert bad_dreams(dreams).active_field('current_hp', 1)[0] < 100


def test_comatose_yawn_and_suppression(neutral_type, hit):
    """Comatose stays effective under Gas and rejects sleep when Yawn expires."""
    key, state = neutral_type
    state = update_active_fields(state, 0, ability=jnp.array([A.NEUTRALIZING_GAS]))
    state = update_active_fields(state, 1, ability=jnp.array([A.COMATOSE]))
    state, applied = suppress_ability(state, 1)
    assert not applied and state.ability[1, 0] == A.COMATOSE
    key, out = hit(key, equip_move(state, 'Yawn'), 0, 0, 0)
    assert out.volatile_status.residuals.yawn_turns[1, 0] == 2
    order = jnp.arange(2)
    key, out = tick_yawn(key, out, order)
    _, out = tick_yawn(key, out, order)
    assert out.volatile_status.residuals.yawn_turns[1, 0] == 0
    assert out.active_field('status', 1)[0] == Status.NONE


@pytest.mark.parametrize('defender_type,defense,terrain,poisoned', [
    (Type.STEEL, A.NONE, TerrainEnum.NONE, True),
    (Type.POISON, A.NONE, TerrainEnum.NONE, True),
    (Type.STEEL, A.IMMUNITY, TerrainEnum.NONE, False),
    (Type.POISON, A.NONE, TerrainEnum.MISTY, False),
])
def test_corrosion_only_bypasses_poison_typing(neutral_type, hit, defender_type, defense, terrain, poisoned):
    """Corrosion lets Toxic land through Poison or Steel typing alone."""
    key, state = neutral_type
    state = equip_move(state.replace(terrain=Terrain(terrain, 5)), 'Toxic')
    state = update_active_fields(state, 0, ability=jnp.array([A.CORROSION]), type_list=jnp.array([Type.POISON, Type.NONE]))
    state = update_active_fields(state, 1, type_list=jnp.array([defender_type, Type.NONE]), ability=jnp.array([defense]))
    _, out = hit(key, state, 0, 0, 0)
    assert out.active_field('status', 1)[0] == (Status.TOXIC if poisoned else Status.NONE)
    assert out.hit_results[0].outcome == (HitOutcome.HIT if poisoned else HitOutcome.FAILED)


def test_corrosion_secondary_and_independent_damage_immunity(neutral_type, hit):
    """A poison secondary can land on Steel when the damaging move reaches it."""
    key, state = neutral_type
    state = update_active_fields(state, 0, ability=jnp.array([A.CORROSION]), item=jnp.array([I.TOXIC_ORB]))
    state = update_active_fields(state, 1, type_list=jnp.array([Type.STEEL, Type.NONE]))
    _, immune = hit(key, equip_move(state, 'Sludge Bomb'), 0, 0, 0)
    assert immune.hit_results[0].outcome == HitOutcome.IMMUNE
    _, out = hit(key, equip_move(state, 'Fling'), 0, 0, 0)
    assert out.hit_results[0].damage > 0 and out.active_field('status', 1)[0] == Status.TOXIC


@pytest.mark.parametrize('ability,mon_type', [(A.CORROSION, Type.POISON), (A.FLOWER_VEIL, Type.GRASS)])
def test_self_inflicted_orb_status(neutral_type, ability, mon_type):
    """A Toxic Orb uses its holder's Corrosion or bypasses its own Flower Veil."""
    key, state = neutral_type
    state = update_active_fields(state, 0, ability=jnp.array([ability]), item=jnp.array([I.TOXIC_ORB]),
                                 type_list=jnp.array([mon_type, Type.NONE]))
    _, out = residual_orbs(key, state, jnp.arange(2))
    assert out.active_field('status', 0)[0] == Status.TOXIC


@pytest.mark.parametrize('source,item,protected', [
    (A.NONE, I.NONE, True), (A.TERAVOLT, I.NONE, False), (A.TERAVOLT, I.ABILITY_SHIELD, True),
])
def test_flower_veil_protects_tera_grass(neutral_type, hit, source, item, protected):
    """Tera Grass enables protection from opposing status, drowsiness and stat drops."""
    key, state = neutral_type
    state = update_active_fields(state, 0, ability=jnp.array([source]))
    state = update_active_fields(state, 1, ability=jnp.array([A.FLOWER_VEIL]), item=jnp.array([item]),
                                 type_list=jnp.array([Type.WATER, Type.NONE]),
                                 tera_type=jnp.array([Type.GRASS]), is_terastallized=jnp.array([True]))
    for move in ('Glare', 'Yawn', 'Baby-Doll Eyes'):
        _, out = hit(key, equip_move(state, move), 0, 0, 0)
        assert out.hit_results[0].outcome == (HitOutcome.FAILED if protected else HitOutcome.HIT)
    self_drop = stages(state, 1, StatEnum.ATTACK, -1)
    assert self_drop.boosts.normal_boosts[1, StatEnum.ATTACK] == -1


def test_flower_veil_protects_grass_only_from_entry_hazards(neutral_type):
    """Entry poison and Webs are external effects, gated by the entrant's current type."""
    key, state = neutral_type
    state = state.replace(hazards=state.hazards.replace(
        toxic_spikes=state.hazards.toxic_spikes.at[1, 0].set(2),
        sticky_webs=state.hazards.sticky_webs.at[1, 0].set(True)))
    team = state.team.replace(ability=state.team.ability.at[1, 1, 0].set(A.FLOWER_VEIL))
    enter = jax.jit(swap_out)
    for mon_type, status, speed in ((Type.GRASS, Status.NONE, 0), (Type.WATER, Status.TOXIC, -1)):
        candidate = state.replace(team=team.replace(
            type_list=team.type_list.at[1, 1].set(jnp.array([mon_type, Type.NONE]))))
        out = enter(key, candidate, 1, 1)
        assert out.active_field('status', 1)[0] == status
        assert out.boosts.normal_boosts[1, StatEnum.SPEED] == speed


@pytest.mark.parametrize('item,status,speed', [(I.NONE, Status.POISON, -1), (I.ABILITY_SHIELD, Status.NONE, 0)])
def test_flower_veil_checks_bypass_on_forced_entry(neutral_type, hit, item, status, speed):
    """Mold Breaker reaches hazards on the dragged entrant, with its own Ability Shield check."""
    key, state = neutral_type
    state = equip_move(state, 'Roar')
    state = update_active_fields(state, 0, ability=jnp.array([A.MOLD_BREAKER]))
    team = state.team.replace(
        ability=state.team.ability.at[1, 1, 0].set(A.FLOWER_VEIL),
        type_list=state.team.type_list.at[1, 1].set(jnp.array([Type.GRASS, Type.NONE])),
        item=state.team.item.at[1, 1, 0].set(item))
    state = state.replace(team=team, roster=state.roster.at[1, 2:].set(False),
        hazards=state.hazards.replace(
            toxic_spikes=state.hazards.toxic_spikes.at[1, 0].set(1),
            sticky_webs=state.hazards.sticky_webs.at[1, 0].set(True)))
    _, out = hit(key, state, 0, 0, 0)
    assert out.active_index[1, 0] == 1
    assert out.active_field('status', 1)[0] == status
    assert out.boosts.normal_boosts[1, StatEnum.SPEED] == speed


def test_curated_projection_for_hit_status_abilities():
    """The opt-in team builder retains the five verified ability names."""
    names = ('Scrappy', "Mind's Eye", 'Comatose', 'Corrosion', 'Flower Veil')
    ids = (A.SCRAPPY, A.MINDS_EYE, A.COMATOSE, A.CORROSION, A.FLOWER_VEIL)
    sets = load_sets()[:6]
    configured = [replace(config, ability=name) for config, name in zip(sets[:5], names, strict=True)]
    pool, reports = make_ability_pool([*configured, sets[5]])
    assert jnp.array_equal(pool.ability[:5, 0], jnp.array(ids))
    assert all(report['ability'] is None for report in reports[:5])
