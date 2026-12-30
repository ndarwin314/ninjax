"""Focused checks for remaining random-battle singles move mechanics."""
import jax.numpy as jnp

from ninjax.enums.abilities import AbilityEnum
from ninjax.enums.moves import HitRule
from ninjax.enums.pokemon import StatEnum, Status
from ninjax.moves.effects import secondary_effects
from ninjax.moves.status import _cost_boost, _take_heart, _tidy_up
from ninjax.side.stat_effects import stat_changes
from ninjax.teams.construction import make_move
from unit_tests.battle.test_battle import neutral_type


def test_tidy_up_clears_both_sides_and_boosts(neutral_type):
    """Tidy Up removes every represented hazard and both substitutes."""
    _, state = neutral_type
    state = state.replace(
        hazards=state.hazards.replace(spikes=jnp.ones_like(state.hazards.spikes),
                                     stealth_rocks=jnp.ones_like(state.hazards.stealth_rocks)),
        volatile_status=state.volatile_status.replace(substitute_hp=jnp.full((2, 1), 10)))
    result = _tidy_up(state, 1)
    assert not jnp.any(result.hazards.spikes)
    assert not jnp.any(result.hazards.stealth_rocks)
    assert not jnp.any(result.volatile_status.substitute_hp)
    assert result.boosts.normal_boosts[1, StatEnum.ATTACK] == 1
    assert result.boosts.normal_boosts[1, StatEnum.SPEED] == 1


def test_take_heart_cures_and_boosts(neutral_type):
    """Take Heart removes a major status and increases both special stats."""
    _, state = neutral_type
    state = state.replace(team=state.team.replace(status=state.team.status.at[0, 0, 0].set(Status.TOXIC)),
                          toxic_counter=state.toxic_counter.at[0, 0].set(4))
    result = _take_heart(state, 0)
    assert result.active.status[0, 0] == Status.NONE
    assert result.toxic_counter[0, 0] == 0
    assert result.boosts.normal_boosts[0, StatEnum.SPECIAL_ATTACK] == 1
    assert result.boosts.normal_boosts[0, StatEnum.SPECIAL_DEFENSE] == 1


def test_cost_boosts_require_hp_and_pay_after_actual_stat_change(neutral_type):
    """Both sacrifice moves fail at low HP and when every stat is capped."""
    _, state = neutral_type
    for name, stats in [('Fillet Away', (StatEnum.ATTACK, StatEnum.SPECIAL_ATTACK, StatEnum.SPEED)),
                        ('Clangorous Soul', (StatEnum.ATTACK, StatEnum.DEFENSE, StatEnum.SPECIAL_ATTACK,
                                             StatEnum.SPECIAL_DEFENSE, StatEnum.SPEED))]:
        move = make_move(name)
        maximum = state.active_stats(0)[0]
        original = state.active.current_hp[0, 0]
        result = _cost_boost(state, 0, move)
        numerator = 50 if name == 'Fillet Away' else 33
        assert result.active.current_hp[0, 0] == original - maximum * numerator // 100
        assert all(result.boosts.normal_boosts[0, stat] > 0 for stat in stats)
        low_team = state.team.replace(current_hp=state.team.current_hp.at[0, 0, 0].set(1))
        low = _cost_boost(state.replace(team=low_team), 0, move)
        assert low.active.current_hp[0, 0] == 1
        capped = state.replace(boosts=state.boosts.replace(normal_boosts=state.boosts.normal_boosts.at[0, 1:6].set(6)))
        assert _cost_boost(capped, 0, move).active.current_hp[0, 0] == original


def test_dragon_darts_is_two_hits_in_singles():
    """Dragon Darts uses the standard fixed-two-hit execution path."""
    move = make_move('Dragon Darts')
    assert move.implemented[0]
    assert move.hit_rule[0] == HitRule.FIXED_TWO


def test_boost_history_records_actual_raises_and_resets(neutral_type):
    """The secondary callbacks react to real boosts, not capped changes or drops."""
    _, state = neutral_type
    boosted = stat_changes(state, 1, jnp.array([StatEnum.ATTACK]), jnp.array([1]))
    assert boosted.damage_history.stats_raised_this_turn[1, 0]
    assert not boosted.damage_history.reset_turn().stats_raised_this_turn[1, 0]
    capped = state.replace(boosts=state.boosts.replace(
        normal_boosts=state.boosts.normal_boosts.at[1, StatEnum.ATTACK].set(6)))
    unchanged = stat_changes(capped, 1, jnp.array([StatEnum.ATTACK]), jnp.array([1]))
    assert not unchanged.damage_history.stats_raised_this_turn[1, 0]
    contrary = state.replace(team=state.team.replace(ability=state.team.ability.at[1, 0, 0].set(AbilityEnum.CONTRARY)))
    lowered = stat_changes(contrary, 1, jnp.array([StatEnum.ATTACK]), jnp.array([1]))
    assert not lowered.damage_history.stats_raised_this_turn[1, 0]


def test_move_secondaries_require_an_earlier_boost(neutral_type):
    """Alluring Voice and Burning Jealousy use the defender's boost history."""
    key, state = neutral_type
    boosted = stat_changes(state, 1, jnp.array([StatEnum.ATTACK]), jnp.array([1]))
    for name in ('Alluring Voice', 'Burning Jealousy'):
        move = make_move(name)
        _, unchanged = secondary_effects(key, state, 0, move)
        _, result = secondary_effects(key, boosted, 0, move)
        if name == 'Alluring Voice':
            assert unchanged.volatile_status.confusion_turns[1, 0] == 0
            assert result.volatile_status.confusion_turns[1, 0] > 0
        else:
            assert unchanged.active.status[1, 0] == Status.NONE
            assert result.active.status[1, 0] == Status.BURN
