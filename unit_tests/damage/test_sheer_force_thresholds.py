"""Sheer Force move preparation and threshold ability reactions."""
import jax
import jax.numpy as jnp
import pytest

from ninjax.calculations.damage import compute_base_power
from ninjax.enums.abilities import AbilityEnum as A
from ninjax.enums.items import ItemEnum as I
from ninjax.enums.moves import MoveFlags
from ninjax.enums.pokemon import StatEnum, Status
from ninjax.moves.effects import after_damage, secondary_effects
from ninjax.moves.finalization import after_move_finished, after_move
from ninjax.moves.hit_resolution import resolve_damaging_hit
from ninjax.moves.routing import prepare_hit_move
from ninjax.records.hits import HitOutcome, HitRecipient, record_hit
from ninjax.side.updates import update_active_fields
from ninjax.teams.construction import make_move
from unit_tests.battle.test_battle import neutral_type
from unit_tests.reference.test_curated_moves import equip_move


prepare = jax.jit(prepare_hit_move)
secondaries = jax.jit(secondary_effects)
finish_target = jax.jit(after_move_finished)


@pytest.mark.parametrize('move_name,expected', [
    ('Flamethrower', True), ('Earthquake', False), ('Fling', False),
    ('Stone Axe', True), ('Ceaseless Edge', True), ('Diamond Storm', True),
    ('Electro Shot', False), ('Order Up', False),
])
def test_sheer_force_marks_original_move_secondaries(neutral_type, move_name, expected):
    """The ability reads native secondary effects before Fling adds its item effect."""
    key, state = neutral_type
    state = update_active_fields(state, 0, ability=jnp.array([A.SHEER_FORCE]), item=jnp.array([I.FLAME_ORB]))
    _, move = prepare(key, state, jnp.int32(0), make_move(move_name))
    assert bool(move.move_flags[0] & MoveFlags.SHEER_FORCE_BOOST) == expected
    if move_name == 'Fling':
        assert move.secondaries.status[0] == Status.BURN


@pytest.mark.parametrize('move_name,field', [('Stone Axe', 'stealth_rocks'), ('Ceaseless Edge', 'spikes')])
def test_sheer_force_suppresses_hazard_callbacks(neutral_type, move_name, field):
    """Moves with empty secondary metadata suppress their hazard callback."""
    key, state = neutral_type
    state = update_active_fields(state, 0, ability=jnp.array([A.SHEER_FORCE]))
    _, move = prepare(key, state, jnp.int32(0), make_move(move_name))
    out = after_damage(state, 0, move)
    assert getattr(out.hazards, field)[1, 0] == 0


@pytest.mark.parametrize('move_name,base', [('Electro Shot', 130), ('Order Up', 80)])
def test_sheer_force_power_only_metadata(neutral_type, move_name, base):
    """Power-only metadata earns the boost without suppressing callbacks."""
    key, state = neutral_type
    state = update_active_fields(state, 0, ability=jnp.array([A.SHEER_FORCE]))
    _, move = prepare(key, state, jnp.int32(0), make_move(move_name))
    power = compute_base_power(state.active[0], state.active[1], move, state.terrain)
    assert power[0] == round(base * 5325 / 4096)


def test_sheer_force_boosts_power_and_suppresses_status(neutral_type):
    """Marked move secondaries are removed while base power receives the factor."""
    key, state = neutral_type
    state = update_active_fields(state, 0, ability=jnp.array([A.SHEER_FORCE]))
    move = make_move('Flamethrower')
    effects = move.secondaries.replace(probabilities=move.secondaries.probabilities.at[0].set(1.))
    move = move.replace(secondaries=effects)
    _, boosted = prepare(key, state, jnp.int32(0), move)
    regular = move.replace(move_flags=move.move_flags & ~int(MoveFlags.SHEER_FORCE_BOOST))
    args = state.active[0], state.active[1]
    plain = compute_base_power(*args, regular, state.terrain)
    power = compute_base_power(*args, boosted, state.terrain)
    assert power[0] == 117 and plain[0] == 90
    _, out = secondaries(key, state, jnp.int32(0), boosted)
    assert out.active_field('status', 1)[0] == Status.NONE


@pytest.mark.parametrize('ability', [A.BERSERK, A.ANGER_SHELL])
@pytest.mark.parametrize('attacker', [0, 1])
def test_half_hp_threshold_before_sitrus(neutral_type, ability, attacker):
    """A hit reaching exactly half HP raises stages before Sitrus Berry heals."""
    _, state = neutral_type
    target = 1 - attacker
    maximum = int(state.active_stats(target)[0])
    threshold = maximum // 2
    state = update_active_fields(state, target, ability=jnp.array([ability]), item=jnp.array([I.SITRUS_BERRY]),
                                 current_hp=jnp.array([threshold]))
    state = record_hit(state, 0, target, HitOutcome.HIT, HitRecipient.POKEMON, 20)
    out = finish_target(state, jnp.int32(target), jnp.int32(attacker), make_move('Tackle'))
    assert out.boosts.normal_boosts[target, StatEnum.SPECIAL_ATTACK] == 1
    assert out.boosts.normal_boosts[target, StatEnum.ATTACK] == (ability == A.ANGER_SHELL)
    assert out.boosts.normal_boosts[target, StatEnum.DEFENSE] == -int(ability == A.ANGER_SHELL)
    assert out.active_field('item', target)[0] == I.NONE
    assert out.active_field('current_hp', target)[0] > threshold


def test_sheer_force_suppresses_threshold_and_life_orb(neutral_type):
    """After-move target abilities and Life Orb recoil are suppressed together."""
    key, state = neutral_type
    state = update_active_fields(state, 0, ability=jnp.array([A.SHEER_FORCE]), item=jnp.array([I.LIFE_ORB]))
    maximum = int(state.active_stats(1)[0])
    state = update_active_fields(state, 1, ability=jnp.array([A.BERSERK]), current_hp=jnp.array([maximum // 2]))
    state = record_hit(state, 0, 1, HitOutcome.HIT, HitRecipient.POKEMON, 20)
    _, move = prepare(key, state, jnp.int32(0), make_move('Flamethrower'))
    hp = state.active_field('current_hp', 0)[0]
    out = finish_target(state, jnp.int32(1), jnp.int32(0), move)
    out = after_move(out, 0, move, True)
    assert out.boosts.normal_boosts[1, StatEnum.SPECIAL_ATTACK] == 0
    assert out.active_field('current_hp', 0)[0] == hp


def test_single_hit_defers_sitrus_until_threshold_reaction(neutral_type):
    """A direct hit holds Sitrus through the target's ability checkpoint."""
    key, state = neutral_type
    state = equip_move(state, 'Tackle')
    maximum = int(state.active_stats(1)[0])
    state = update_active_fields(state, 1, ability=jnp.array([A.BERSERK]), item=jnp.array([I.SITRUS_BERRY]),
                                 current_hp=jnp.array([maximum // 2 + 1]))
    _, out, _, _ = jax.jit(resolve_damaging_hit)(key, state, jnp.int32(0), make_move('Tackle'))
    assert out.active_field('current_hp', 1)[0] <= maximum // 2
    assert out.active_field('item', 1)[0] == I.SITRUS_BERRY
    out = finish_target(out, jnp.int32(1), jnp.int32(0), make_move('Tackle'))
    assert out.boosts.normal_boosts[1, StatEnum.SPECIAL_ATTACK] == 1
    assert out.active_field('item', 1)[0] == I.NONE


def test_beat_up_checks_sitrus_between_hits(neutral_type):
    """Beat Up uses its multi-hit berry timing despite the default hit rule."""
    key, state = neutral_type
    state = equip_move(state, 'Beat Up')
    maximum = int(state.active_stats(1)[0])
    state = update_active_fields(state, 1, ability=jnp.array([A.BERSERK]), item=jnp.array([I.SITRUS_BERRY]),
                                 current_hp=jnp.array([maximum // 2 + 1]))
    _, out, _, _ = jax.jit(resolve_damaging_hit)(key, state, jnp.int32(0), make_move('Beat Up'))
    assert out.active_field('item', 1)[0] == I.NONE


def test_slow_start_halves_body_press_offense(neutral_type):
    """Body Press uses the physical Attack modifier despite reading Defense."""
    key, state = neutral_type
    state = equip_move(state, 'Body Press')
    state = update_active_fields(state, 0, ability=jnp.array([A.SLOW_START]))
    v = state.volatile_status
    slow = state.replace(volatile_status=v.replace(ability_state=v.ability_state.replace(
        slow_start_turns=v.ability_state.slow_start_turns.at[0, 0].set(5))))
    run = jax.jit(resolve_damaging_hit)
    _, _, regular, _ = run(key, state, jnp.int32(0), make_move('Body Press'))
    _, _, penalized, _ = run(key, slow, jnp.int32(0), make_move('Body Press'))
    assert penalized[0] < regular[0]
    assert regular[0] - 3 <= 2 * penalized[0] <= regular[0] + 3
