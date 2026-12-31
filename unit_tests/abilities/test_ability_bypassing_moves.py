"""Ability bypass through the shared accuracy, damage and reaction paths."""
import jax
import jax.numpy as jnp
import pytest

from ninjax.ability_effects import override_ability, resume_ability, start_ability, update_ability_cures
from ninjax.battle.environment import Battle
from ninjax.battle.scheduler import _queue_actions
from ninjax.battle.types import ActionType, BattleAction
from ninjax.enums.abilities import AbilityEnum as A
from ninjax.enums.field import Terrain, TerrainEnum
from ninjax.enums.items import ItemEnum as I
from ninjax.enums.pokemon import StatEnum, Status, Type
from ninjax.moves.execution import _prepare_explosion
from ninjax.moves.routing import move_not_drawn_in, prepare_hit_move
from ninjax.records.events import EventKind
from ninjax.records.hits import HitOutcome
from ninjax.side.residual_conditions import tick_yawn
from ninjax.side.updates import update_active
from ninjax.teams.construction import make_move
from unit_tests.battle.test_battle import neutral_type
from unit_tests.reference.test_curated_moves import equip_move


@pytest.fixture(scope='module')
def route_ability_bypass():
    """Compile one ordinary hit path for the ability bypass cases."""
    return jax.jit(move_not_drawn_in)


@pytest.fixture(scope='module')
def queue_actions():
    """Compile the scheduler's action selection boundary once."""
    return jax.jit(_queue_actions)


@pytest.mark.parametrize('name', ['Sunsteel Strike', 'Moongeist Beam', 'Photon Geyser'])
def test_bypass_multiscale(neutral_type, route_ability_bypass, name):
    """All three moves bypass damage reduction unless Ability Shield is active."""
    key, state = neutral_type
    state = equip_move(state, name)
    assert make_move(name).implemented[0] and make_move(name).ignore_ability[0]
    mon = state.active[1]
    multiscale = mon.replace(ability=jnp.array([A.MULTISCALE]))
    _, plain = route_ability_bypass(key, state, 0, 0, 0)
    _, ignored = route_ability_bypass(key, update_active(state, 1, multiscale), 0, 0, 0)
    damage = plain.hit_results[0].damage
    assert damage > 0
    assert ignored.hit_results[0].damage == damage
    assert ignored.ability[1, 0] == A.MULTISCALE

    shielded = update_active(state, 1, multiscale.replace(item=jnp.array([I.ABILITY_SHIELD])))
    _, shield = route_ability_bypass(key, shielded, 0, 0, 0)
    _, suppressed = route_ability_bypass(key, shielded.replace(magic_room_duration=2), 0, 0, 0)
    assert shield.hit_results[0].damage < damage
    assert suppressed.hit_results[0].damage == damage


def test_moongeist_beam_preserves_type_immunity(neutral_type, route_ability_bypass):
    """Ignoring an ability does not let a Ghost move hit a Normal target."""
    key, state = neutral_type
    state = equip_move(state, 'Moongeist Beam')
    state = update_active(state, 1, state.active[1].replace(type_list=jnp.array([Type.NORMAL, Type.NONE])))
    _, out = route_ability_bypass(key, state, 0, 0, 0)
    assert out.hit_results[0].outcome == HitOutcome.IMMUNE


def test_bypass_also_applies_to_absorption(neutral_type, route_ability_bypass):
    """An ability intercept uses the same scoped rule as the damage path."""
    key, state = neutral_type
    state = equip_move(state, 'Moongeist Beam')
    moves = state.team.moves
    # Use Water typing to exercise an absorption branch with the bypass flag.
    moves = moves.replace(type=moves.type.at[0, 0, 0, 0].set(Type.WATER))
    state = state.replace(team=state.team.replace(moves=moves))
    absorber = state.active[1].replace(ability=jnp.array([A.WATER_ABSORB]))
    state = update_active(state, 1, absorber)
    _, ignored = route_ability_bypass(key, state, 0, 0, 0)
    assert ignored.hit_results[0].outcome == HitOutcome.HIT
    shielded = update_active(state, 1, absorber.replace(item=jnp.array([I.ABILITY_SHIELD])))
    _, absorbed = route_ability_bypass(key, shielded, 0, 0, 0)
    assert absorbed.hit_results[0].outcome == HitOutcome.IMMUNE


def test_sunsteel_strike_respects_rough_skin(neutral_type, route_ability_bypass):
    """An unbreakable contact reaction still costs the attacker HP."""
    key, state = neutral_type
    state = equip_move(state, 'Sunsteel Strike')
    state = update_active(state, 1, state.active[1].replace(ability=jnp.array([A.ROUGH_SKIN])))
    _, out = route_ability_bypass(key, state, 0, 0, 0)
    assert out.hit_results[0].outcome == HitOutcome.HIT
    assert out.active.current_hp[0, 0] < state.active.current_hp[0, 0]


@pytest.mark.parametrize('item,expected_hp', [(I.NONE, 0), (I.FOCUS_SASH, 1), (I.ABILITY_SHIELD, 1)])
def test_sunsteel_strike_survival_checks(neutral_type, route_ability_bypass, item, expected_hp):
    """Sturdy is bypassed while Focus Sash and Ability Shield still work."""
    key, state = neutral_type
    state = equip_move(state, 'Sunsteel Strike')
    state = update_active(state, 1, state.active[1].replace(ability=jnp.array([A.STURDY]), item=jnp.array([item])))
    stages = state.boosts.normal_boosts.at[0, StatEnum.ATTACK].set(6).at[1, StatEnum.DEFENSE].set(-6)
    state = state.replace(boosts=state.boosts.replace(normal_boosts=stages))
    _, out = route_ability_bypass(key, state, 0, 0, 0)
    assert out.active.current_hp[1, 0] == expected_hp


def test_mycelium_might_marks_only_status_moves_for_ability_bypass(neutral_type):
    """The source ability marks status moves during transient hit preparation."""
    key, state = neutral_type
    state = update_active(state, 0, state.active[0].replace(ability=jnp.array([A.MYCELIUM_MIGHT])))

    key, status = prepare_hit_move(key, state, 0, make_move('Calm Mind'))
    key, damaging = prepare_hit_move(key, state, 0, make_move('Dragon Pulse'))
    suppressed_state = update_active(state, 1, state.active[1].replace(ability=jnp.array([A.NEUTRALIZING_GAS])))
    _, suppressed = prepare_hit_move(key, suppressed_state, 0, make_move('Calm Mind'))

    assert status.ignore_ability[0]
    assert not damaging.ignore_ability[0]
    assert not suppressed.ignore_ability[0]


@pytest.mark.parametrize('shielded,expected', [(False, True), (True, False)])
def test_mycelium_might_status_bypasses_good_as_gold(neutral_type, route_ability_bypass, shielded, expected):
    """Good as Gold blocks Mycelium Might's status move through Ability Shield."""
    key, state = neutral_type
    state = equip_move(state, 'Taunt')
    item = I.ABILITY_SHIELD if shielded else I.NONE
    state = update_active(state, 0, state.active[0].replace(ability=jnp.array([A.MYCELIUM_MIGHT])))
    state = update_active(state, 1, state.active[1].replace(ability=jnp.array([A.GOOD_AS_GOLD]), item=jnp.array([item])))

    _, out = route_ability_bypass(key, state, 0, 0, 0)

    assert (out.volatile_status.restrictions.taunt_turns[1, 0] > 0) == expected


@pytest.mark.parametrize(('name', 'trick_room', 'priority', 'opposing_ability', 'first'), [
    ('Calm Mind', False, 0, A.NONE, 1),
    ('Calm Mind', True, 0, A.NONE, 1),
    ('Calm Mind', False, 1, A.NONE, 0),
    ('Calm Mind', False, 0, A.NEUTRALIZING_GAS, 0),
    ('Dragon Pulse', False, 0, A.NONE, 0),
])
def test_mycelium_might_same_bracket_order(neutral_type, queue_actions, name, trick_room, priority,
                                          opposing_ability, first):
    """Order Status selections after same-priority foes while preserving integer priority."""
    key, state = neutral_type
    state = equip_move(state, name, player=0)
    state = equip_move(state, 'Dragon Pulse', player=1)
    user = state.active[0]
    moves = user.moves.replace(priority=user.moves.priority.at[0, 0].set(priority))
    state = update_active(state, 0, user.replace(ability=jnp.array([A.MYCELIUM_MIGHT]), moves=moves))
    state = update_active(state, 1, state.active[1].replace(ability=jnp.array([opposing_ability])))
    # Speed would give the Mycelium Might holder the first action in either field mode.
    own_stage = -6 if trick_room else 6
    foe_stage = 6 if trick_room else -6
    boosts = state.boosts.normal_boosts.at[0, StatEnum.SPEED].set(own_stage)
    boosts = boosts.at[1, StatEnum.SPEED].set(foe_stage)
    state = state.replace(boosts=state.boosts.replace(normal_boosts=boosts),
                          trick_room_duration=jnp.asarray(5 if trick_room else 0, jnp.int32))
    episode, _ = Battle(state.team).reset(key)
    episode = episode.replace(battle=state)
    actions = BattleAction(jnp.array([0, 0], jnp.int32), jnp.full(2, ActionType.ATTACK, jnp.int32))

    queued = queue_actions(episode, actions)

    assert queued.order[0] == first
    priorities = queued.battle.volatile_status.queued_move.queued_priority[:, 0]
    assert priorities.dtype == jnp.int32
    assert jnp.array_equal(priorities, jnp.array([priority, 0], jnp.int32))


@pytest.mark.parametrize(('ability', 'move', 'status'), [
    (A.MYCELIUM_MIGHT, 'Spore', Status.SLEEP),
    (A.MOLD_BREAKER, 'Nuzzle', Status.PARALYZE),
])
def test_bypass_major_status_immunity(neutral_type, route_ability_bypass, ability, move, status):
    """Major-status application uses the same move-scoped ability as hit routing."""
    key, state = neutral_type
    state = equip_move(state, move)
    state = update_active(state, 0, state.active[0].replace(ability=jnp.array([ability])))
    target = state.active[1].replace(ability=jnp.array([A.PURIFYING_SALT]))
    _, out = route_ability_bypass(key, update_active(state, 1, target), 0, 0, 0)
    _, shielded = route_ability_bypass(
        key, update_active(state, 1, target.replace(item=jnp.array([I.ABILITY_SHIELD]))), 0, 0, 0)
    assert out.active.status[1, 0] == status
    assert shielded.active.status[1, 0] == Status.NONE


@pytest.mark.parametrize(('move', 'breakable', 'unbreakable'), [
    ('Dragon Pulse', A.MULTISCALE, A.SHADOW_SHIELD),
    ('Earthquake', A.FILTER, A.PRISM_ARMOR),
])
def test_mold_breaker_respects_unbreakable_damage_reduction(neutral_type, route_ability_bypass, move,
                                                          breakable, unbreakable):
    """Defensive abilities that share damage modifiers have distinct bypass rules."""
    key, state = neutral_type
    state = equip_move(state, move)
    state = update_active(state, 0, state.active[0].replace(ability=jnp.array([A.MOLD_BREAKER])))
    target = state.active[1].replace(type_list=jnp.array([Type.FIRE, Type.NONE]))
    _, bypassed = route_ability_bypass(
        key, update_active(state, 1, target.replace(ability=jnp.array([breakable]))), 0, 0, 0)
    _, reduced = route_ability_bypass(
        key, update_active(state, 1, target.replace(ability=jnp.array([unbreakable]))), 0, 0, 0)
    assert reduced.hit_results[0].damage < bypassed.hit_results[0].damage


def test_mold_breaker_bypasses_opposing_damp_before_explosion(neutral_type):
    """Explosion's setup honors move bypass and the defender's Ability Shield."""
    key, state = neutral_type
    state = equip_move(state, 'Explosion')
    state = update_active(state, 0, state.active[0].replace(ability=jnp.array([A.MOLD_BREAKER])))
    target = state.active[1].replace(ability=jnp.array([A.DAMP]))
    _, exploded, ready = _prepare_explosion(key, update_active(state, 1, target), 0, 0)
    _, blocked, shielded = _prepare_explosion(
        key, update_active(state, 1, target.replace(item=jnp.array([I.ABILITY_SHIELD]))), 0, 0)
    assert ready and exploded.active.current_hp[0, 0] == 0
    assert not shielded and blocked.active.current_hp[0, 0] > 0


@pytest.mark.parametrize('ability', [A.MOLD_BREAKER, A.TERAVOLT, A.TURBOBLAZE])
def test_bypass_variants_reveal_on_reset(neutral_type, ability):
    """Reset reveals the source's own named identity to both players."""
    key, state = neutral_type
    assert len({A.MOLD_BREAKER, A.TERAVOLT, A.TURBOBLAZE}) == 3
    state = update_active(state, 1, state.active[1].replace(ability=jnp.array([ability])))
    episode, _ = Battle(state.team).reset(key)
    assert episode.battle.known_abilities[1, 0] == ability
    _, move = prepare_hit_move(key, episode.battle_with_writer(), 1, make_move('Dragon Pulse'))
    assert move.ignore_ability[0]


@pytest.mark.parametrize('name,ability,item,stage,expected', [
    ('Baby-Doll Eyes', A.CLEAR_BODY, I.NONE, StatEnum.ATTACK, -1),
    ('Baby-Doll Eyes', A.CLEAR_BODY, I.ABILITY_SHIELD, StatEnum.ATTACK, 0),
    ('Baby-Doll Eyes', A.FULL_METAL_BODY, I.NONE, StatEnum.ATTACK, 0),
    ('Baby-Doll Eyes', A.CONTRARY, I.NONE, StatEnum.ATTACK, -1),
    ('Baby-Doll Eyes', A.CONTRARY, I.ABILITY_SHIELD, StatEnum.ATTACK, 1),
    ('Baby-Doll Eyes', A.SIMPLE, I.NONE, StatEnum.ATTACK, -1),
    ('Baby-Doll Eyes', A.SIMPLE, I.ABILITY_SHIELD, StatEnum.ATTACK, -2),
    ('Fire Lash', A.BIG_PECKS, I.NONE, StatEnum.DEFENSE, -1),
    ('Fire Lash', A.BIG_PECKS, I.ABILITY_SHIELD, StatEnum.DEFENSE, 0),
    ('Mud-Slap', A.KEEN_EYE, I.NONE, 6, -1),
    ('Mud-Slap', A.KEEN_EYE, I.ABILITY_SHIELD, 6, 0),
])
def test_move_scoped_stat_changes(neutral_type, route_ability_bypass, name, ability, item, stage, expected):
    """Primary and secondary changes honor the target's scoped protections and transforms."""
    key, state = neutral_type
    state = equip_move(state, name, player=1)
    state = update_active(state, 1, state.active[1].replace(ability=jnp.array([A.TURBOBLAZE])))
    state = update_active(state, 0, state.active[0].replace(ability=jnp.array([ability]), item=jnp.array([item])))
    _, out = route_ability_bypass(key, state, 1, 0, 0)
    changes = jnp.concatenate((out.boosts.normal_boosts[0], out.boosts.acc_boosts[0]))
    assert changes[stage] == expected
    assert out.ability[0, 0] == ability


@pytest.mark.parametrize('ability,item,rooted,switched', [
    (A.SUCTION_CUPS, I.NONE, False, True),
    (A.SUCTION_CUPS, I.ABILITY_SHIELD, False, False),
    (A.GUARD_DOG, I.NONE, False, True),
    (A.NONE, I.NONE, True, False),
    (A.MAGIC_BOUNCE, I.NONE, False, True),
])
def test_mycelium_might_drag(neutral_type, route_ability_bypass, ability, item, rooted, switched):
    """Whirlwind bypasses drag abilities and preserves Ingrain and Ability Shield."""
    key, state = neutral_type
    state = equip_move(state, 'Whirlwind')
    state = update_active(state, 0, state.active[0].replace(ability=jnp.array([A.MYCELIUM_MIGHT])))
    state = update_active(state, 1, state.active[1].replace(ability=jnp.array([ability]), item=jnp.array([item])))
    v = state.volatile_status
    state = state.replace(volatile_status=v.replace(residuals=v.residuals.replace(
        ingrain=v.residuals.ingrain.at[1, 0].set(rooted))))
    _, out = route_ability_bypass(key, state, 0, 0, 0)
    assert (out.active_index[1, 0] != 0) == switched
    assert out.active_index[0, 0] == 0


@pytest.mark.parametrize('name', ['Knock Off', 'Thief', 'Trick'])
@pytest.mark.parametrize('bypass,shielded', [(False, False), (True, False), (True, True)])
def test_move_scoped_sticky_hold(neutral_type, route_ability_bypass, name, bypass, shielded):
    """TakeItem honors bypass, while Trick's initial Sticky Hold check still blocks."""
    key, state = neutral_type
    state = equip_move(state, name)
    source = A.TERAVOLT if bypass else A.NONE
    item = I.ABILITY_SHIELD if shielded else I.LEFTOVERS
    state = update_active(state, 0, state.active[0].replace(ability=jnp.array([source])))
    state = update_active(state, 1, state.active[1].replace(ability=jnp.array([A.STICKY_HOLD]), item=jnp.array([item])))
    _, out = route_ability_bypass(key, state, 0, 0, 0)
    removed = bypass and not shielded and name != 'Trick'
    assert out.active.item[1, 0] == (I.NONE if removed else item)
    assert out.active.item[0, 0] == (item if removed and name != 'Knock Off' else I.NONE)


@pytest.mark.parametrize('name,field', [
    ('Taunt', 'taunt_turns'), ('Disable', 'disable_turns'),
    ('Encore', 'encore_turns'), ('Torment', 'tormented'),
])
@pytest.mark.parametrize('shielded', [False, True])
def test_mycelium_might_restrictions(neutral_type, route_ability_bypass, name, field, shielded):
    """Aroma Veil protects timed and persistent restrictions through Ability Shield."""
    key, state = neutral_type
    state = equip_move(equip_move(state, name), 'Tackle', player=1)
    state = update_active(state, 0, state.active[0].replace(ability=jnp.array([A.MYCELIUM_MIGHT])))
    item = I.ABILITY_SHIELD if shielded else I.NONE
    state = update_active(state, 1, state.active[1].replace(ability=jnp.array([A.AROMA_VEIL]), item=jnp.array([item])))
    v = state.volatile_status
    state = state.replace(volatile_status=v.replace(move_history=v.move_history.replace(
        last_move_id=v.move_history.last_move_id.at[1, 0].set(make_move('Tackle').identifier[0]))))
    _, out = route_ability_bypass(key, state, 0, 0, 0)
    assert bool(getattr(out.volatile_status.restrictions, field)[1, 0]) == (not shielded)
    assert out.hit_results[0].outcome == (HitOutcome.FAILED if shielded else HitOutcome.HIT)


@pytest.mark.parametrize('name,ability,cure_item,condition', [
    ('Confuse Ray', A.OWN_TEMPO, I.LUM_BERRY, 'confusion'),
    ('Taunt', A.OBLIVIOUS, I.MENTAL_HERB, 'taunt'),
    ('Spore', A.INSOMNIA, I.CHESTO_BERRY, 'status'),
    ('Glare', A.LIMBER, I.LUM_BERRY, 'status'),
])
def test_items_precede_ability_cures(neutral_type, route_ability_bypass, name, ability, cure_item, condition):
    """Bypassed effects succeed, then items have their chance before onUpdate cures."""
    key, state = neutral_type
    state = equip_move(state, name)
    state = update_active(state, 0, state.active[0].replace(ability=jnp.array([A.MYCELIUM_MIGHT])))
    defender = state.active[1].replace(ability=jnp.array([ability]))

    for item in (I.NONE, cure_item, I.ABILITY_SHIELD):
        candidate = update_active(state, 1, defender.replace(item=jnp.array([item])))
        _, landed = route_ability_bypass(key, candidate, 0, 0, 0)
        v = landed.volatile_status
        applied = {
            'confusion': v.confusion_turns[1, 0] > 0,
            'taunt': v.restrictions.taunt_turns[1, 0] > 0,
            'status': landed.active_field('status', 1)[0] != Status.NONE,
        }[condition]
        assert bool(applied) == (item == I.NONE)
        assert landed.active_field('item', 1)[0] == (I.ABILITY_SHIELD if item == I.ABILITY_SHIELD else I.NONE)
        if item != I.ABILITY_SHIELD:
            assert landed.hit_results[0].outcome == HitOutcome.HIT

        out = update_ability_cures(landed)
        assert out.active.status[1, 0] == Status.NONE
        assert out.volatile_status.confusion_turns[1, 0] == 0
        assert out.volatile_status.restrictions.taunt_turns[1, 0] == 0
        if item == I.NONE:
            assert out.known_abilities[1, 0] == ability


@pytest.mark.parametrize('item,expected', [(I.NONE, True), (I.ABILITY_SHIELD, False)])
def test_yawn_bypasses_insomnia_only_on_application(neutral_type, route_ability_bypass, item, expected):
    """Drowsiness can land through Insomnia and still clear without causing sleep."""
    key, state = neutral_type
    state = equip_move(state, 'Yawn')
    state = update_active(state, 0, state.active[0].replace(ability=jnp.array([A.MYCELIUM_MIGHT])))
    state = update_active(state, 1, state.active[1].replace(ability=jnp.array([A.INSOMNIA]), item=jnp.array([item])))
    key, out = route_ability_bypass(key, state, 0, 0, 0)
    assert bool(out.volatile_status.residuals.yawn_turns[1, 0]) == expected
    order = jnp.arange(2)
    key, out = tick_yawn(key, out, order)
    _, out = tick_yawn(key, out, order)
    assert out.volatile_status.residuals.yawn_turns[1, 0] == 0
    assert out.active.status[1, 0] == Status.NONE


def test_shielded_magic_bounce_reflects_yawn(neutral_type, route_ability_bypass):
    """Ability Shield enables the drowsiness callback for the reflected target."""
    key, state = neutral_type
    state = equip_move(state, 'Yawn')
    state = update_active(state, 0, state.active[0].replace(ability=jnp.array([A.MYCELIUM_MIGHT])))
    reflector = state.active[1].replace(ability=jnp.array([A.MAGIC_BOUNCE]))
    _, bypassed = route_ability_bypass(key, update_active(state, 1, reflector), 0, 0, 0)
    reflector = reflector.replace(item=jnp.array([I.ABILITY_SHIELD]))
    _, reflected = route_ability_bypass(key, update_active(state, 1, reflector), 0, 0, 0)
    assert jnp.array_equal(bypassed.volatile_status.residuals.yawn_turns[:, 0], jnp.array([0, 2]))
    assert jnp.array_equal(reflected.volatile_status.residuals.yawn_turns[:, 0], jnp.array([2, 0]))


@pytest.mark.parametrize('name,terrain', [('Confuse Ray', TerrainEnum.MISTY), ('Yawn', TerrainEnum.ELECTRIC)])
def test_bypassed_levitate_uses_terrain_protection(neutral_type, route_ability_bypass, name, terrain):
    """The terrain grounds a target for which the move bypasses Levitate."""
    key, state = neutral_type
    state = equip_move(state.replace(terrain=Terrain(terrain, 5)), name)
    state = update_active(state, 0, state.active[0].replace(ability=jnp.array([A.MYCELIUM_MIGHT])))
    defender = state.active[1].replace(ability=jnp.array([A.LEVITATE]))
    _, grounded = route_ability_bypass(key, update_active(state, 1, defender), 0, 0, 0)
    _, airborne = route_ability_bypass(
        key, update_active(state, 1, defender.replace(item=jnp.array([I.ABILITY_SHIELD]))), 0, 0, 0)
    assert grounded.hit_results[0].outcome == HitOutcome.FAILED
    assert airborne.hit_results[0].outcome == HitOutcome.HIT


def test_bypassed_levitate_uses_psychic_terrain(neutral_type, route_ability_bypass):
    """Priority is blocked when the move grounds a Levitate target for TryHit."""
    key, state = neutral_type
    state = equip_move(state.replace(terrain=Terrain(TerrainEnum.PSYCHIC, 5)), 'Quick Attack')
    state = update_active(state, 0, state.active[0].replace(ability=jnp.array([A.TERAVOLT])))
    defender = state.active[1].replace(ability=jnp.array([A.LEVITATE]))
    _, grounded = route_ability_bypass(key, update_active(state, 1, defender), 0, 0, 0)
    _, airborne = route_ability_bypass(
        key, update_active(state, 1, defender.replace(item=jnp.array([I.ABILITY_SHIELD]))), 0, 0, 0)
    assert grounded.hit_results[0].outcome == HitOutcome.BLOCKED
    assert airborne.hit_results[0].outcome == HitOutcome.HIT


@pytest.mark.parametrize('source,item,applies', [
    (A.MYCELIUM_MIGHT, I.NONE, False),
    (A.TERAVOLT, I.NONE, True),
    (A.TERAVOLT, I.ABILITY_SHIELD, False),
])
def test_bypass_confusion_secondary(neutral_type, route_ability_bypass, source, item, applies):
    """A damaging move's confusion secondary uses the same scoped ability."""
    key, state = neutral_type
    state = equip_move(state, 'Water Pulse')
    user = state.active[0]
    secondaries = user.moves.secondaries
    probabilities = secondaries.probabilities.at[0, 0].set(1.)
    moves = user.moves.replace(secondaries=secondaries.replace(probabilities=probabilities))
    state = update_active(state, 0, user.replace(ability=jnp.array([source]), moves=moves))
    state = update_active(state, 1, state.active[1].replace(ability=jnp.array([A.OWN_TEMPO]), item=jnp.array([item])))
    _, landed = route_ability_bypass(key, state, 0, 0, 0)
    assert bool(landed.volatile_status.confusion_turns[1, 0]) == applies
    assert update_ability_cures(landed).volatile_status.confusion_turns[1, 0] == 0


@pytest.mark.parametrize('source,shielded,affected', [
    (A.SOUNDPROOF, False, False), (A.MYCELIUM_MIGHT, False, True), (A.MYCELIUM_MIGHT, True, False),
])
def test_perish_song_checks_foe_soundproof(neutral_type, route_ability_bypass, source, shielded, affected):
    """Perish Song always reaches its singer and checks the opponent separately."""
    key, state = neutral_type
    state = equip_move(state, 'Perish Song')
    state = update_active(state, 0, state.active[0].replace(ability=jnp.array([source])))
    item = I.ABILITY_SHIELD if shielded else I.NONE
    state = update_active(state, 1, state.active[1].replace(ability=jnp.array([A.SOUNDPROOF]), item=jnp.array([item])))
    _, out = route_ability_bypass(key, state, 0, 0, 0)
    assert out.perish_turns[0, 0] == 4
    assert bool(out.perish_turns[1, 0] >= 0) == affected


def test_bypass_reveals_on_replacement_and_resume(neutral_type):
    """A replaced ability and one resumed after Neutralizing Gas reveal their correct IDs."""
    key, state = neutral_type
    changed, success = override_ability(state, 0, A.TERAVOLT, True)
    assert success and changed.known_abilities[0, 0] == A.TERAVOLT
    _, move = prepare_hit_move(key, changed, 0, make_move('Glare'))
    assert move.ignore_ability[0]

    state = update_active(state, 0, state.active[0].replace(ability=jnp.array([A.TURBOBLAZE])))
    suppressed = update_active(state, 1, state.active[1].replace(ability=jnp.array([A.NEUTRALIZING_GAS])))
    suppressed = start_ability(suppressed, 0, entering=True)
    assert suppressed.known_abilities[0, 0] == -1
    resumed = resume_ability(state, 0, suppressed.ability[0, 0])
    reveals = resumed.events.valid & (resumed.events.kind == EventKind.ABILITY)
    assert resumed.known_abilities[0, 0] == A.TURBOBLAZE
    assert jnp.any(reveals & (resumed.events.detail == A.TURBOBLAZE))
