"""Damage abilities whose modifiers depend on battle execution context."""
import jax
import jax.numpy as jnp
import pytest

from ninjax.ability_effects import start_ability
from ninjax.battle.environment import Battle
from ninjax.battle.scheduler import replace_player
from ninjax.battle.types import BattleAction, Phase
from ninjax.calculations.damage import compute_base_damage, compute_base_power
from ninjax.enums.abilities import AbilityEnum as A
from ninjax.enums.pokemon import Status
from ninjax.moves.hit_resolution import resolve_damaging_hit
from ninjax.side.updates import update_active_fields
from ninjax.teams.construction import make_move
from unit_tests.battle.test_battle import neutral_type


hit = jax.jit(resolve_damaging_hit)


@pytest.mark.parametrize('count,expected', [(0, 100), (1, 110), (2, 120), (3, 130), (4, 140), (5, 150), (8, 150)])
def test_supreme_overlord_fixed_point_table(neutral_type, count, expected):
    """The cached count supplies the pinned factors and caps at five."""
    _, state = neutral_type
    attacker = state.active[0].replace(ability=jnp.array([A.SUPREME_OVERLORD]))
    move = make_move('Tackle').replace(base_power=jnp.array([100]))
    power = compute_base_power(attacker, state.active[1], move, state.terrain, supreme_overlord_fallen=count)
    assert power[0] == expected


def test_supreme_overlord_snapshots_faints(neutral_type):
    """Later faints do not change the boost until a fresh ability start."""
    _, state = neutral_type
    state = update_active_fields(state, 0, ability=jnp.array([A.SUPREME_OVERLORD]))
    state = state.replace(damage_history=state.damage_history.replace(total_fainted=jnp.array([2, 0])))
    state = start_ability(state, 0)
    state = state.replace(damage_history=state.damage_history.replace(total_fainted=jnp.array([4, 0])))
    assert state.volatile_status.ability_state.supreme_overlord_fallen[0, 0] == 2
    state = start_ability(state, 0)
    assert state.volatile_status.ability_state.supreme_overlord_fallen[0, 0] == 4


@pytest.mark.parametrize('player', [0, 1])
def test_analytic_reads_live_queued_actor(neutral_type, player):
    """Only a living active opponent with a pending move denies Analytic."""
    key, state = neutral_type
    target = 1 - player
    state = update_active_fields(state, player, ability=jnp.array([A.ANALYTIC]))
    queued = state.volatile_status.queued_move
    queued = queued.replace(pending_move=queued.pending_move.at[target, 0].set(True),
                            pending_actor_slot=queued.pending_actor_slot.at[target, 0].set(0))
    state = state.replace(volatile_status=state.volatile_status.replace(queued_move=queued))
    move = make_move('Tackle')
    _, _, pending_damage, _ = hit(key, state, jnp.int32(player), move)
    queued = queued.replace(pending_actor_slot=queued.pending_actor_slot.at[target, 0].set(1))
    displaced = state.replace(volatile_status=state.volatile_status.replace(queued_move=queued))
    _, _, displaced_damage, _ = hit(key, displaced, jnp.int32(player), move)
    queued = queued.replace(pending_move=queued.pending_move.at[target, 0].set(False))
    completed = state.replace(volatile_status=state.volatile_status.replace(queued_move=queued))
    _, _, completed_damage, _ = hit(key, completed, jnp.int32(player), move)
    assert displaced_damage[0] > pending_damage[0]
    assert completed_damage[0] == displaced_damage[0]


@pytest.mark.parametrize('name', ['Tackle', 'Shadow Ball', 'Body Press', 'Foul Play'])
def test_stakeout_modifies_category_stat(neutral_type, name):
    """The move's attacking-stat event uses its category, even with alternate stat selection."""
    _, state = neutral_type
    move = make_move(name)
    stats = jnp.full((6,), 100)
    args = (jnp.array([A.STAKEOUT]), jnp.array([A.NONE]), 1., jnp.array([100]),
            stats, stats, move, jnp.array([100]), jnp.array([Status.NONE]), jnp.array([Status.NONE]))
    normal = compute_base_damage(*args)
    boosted = compute_base_damage(*args, stakeout_boost=True)
    assert boosted[0] > normal[0]


@pytest.mark.parametrize('player', [0, 1])
def test_stakeout_checks_target_entry_turn(neutral_type, player):
    """An entrant is boosted against only during its entry turn."""
    key, state = neutral_type
    target = 1 - player
    state = update_active_fields(state, player, ability=jnp.array([A.STAKEOUT]))
    v = state.volatile_status
    state = state.replace(turn_number=jnp.int32(4), volatile_status=v.replace(
        entry_turn=v.entry_turn.at[target, 0].set(4)))
    _, _, first, _ = hit(key, state, jnp.int32(player), make_move('Tackle'))
    later = state.replace(turn_number=jnp.int32(5))
    _, _, second, _ = hit(key, later, jnp.int32(player), make_move('Tackle'))
    assert first[0] > second[0]


@pytest.mark.parametrize('field_pending,expected', [(True, 4), (False, 3)])
def test_replacement_entry_turn_matches_action_phase(neutral_type, field_pending, expected):
    """Post-residual replacements are active before the next action phase."""
    key, state = neutral_type
    with jax.disable_jit():
        episode, _ = Battle(state.team).reset(key)
        episode = episode.replace(battle=episode.battle.replace(turn_number=jnp.int32(4)),
                                  field_pending=jnp.bool_(field_pending),
                                  phase=jnp.int32(Phase.REPLACEMENT),
                                  acting_player_mask=jnp.array([False, True]))
        action = BattleAction.from_legacy(jnp.array([14, 9]))
        result, _ = replace_player(jnp.int32(1), (episode, action))
    assert result.battle.active_index[1, 0] == 1
    assert result.battle.volatile_status.entry_turn[1, 0] == expected
