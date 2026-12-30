"""Low-memory switch event boundary checks."""
from functools import partial

import jax
import jax.numpy as jnp
import numpy as np

from ninjax.battle.environment import Battle
from ninjax.battle.scheduler import replace_active, replace_player
from ninjax.battle.types import BattleAction, Phase
from ninjax.battle.switching import execute_forced_switch, prepare_forced_switch, swap_out
from ninjax.enums.abilities import AbilityEnum
from ninjax.enums.pokemon import Status
from ninjax.records.events import EventKind, emit, gate_events
from ninjax.records.pending import commit_pending, empty_pending
from unit_tests.battle.test_battle import neutral_type


def test_switch_preserves_appearance_and_callback_order(neutral_type):
    """The live SWITCH row precedes departure cure and entry hazard damage."""
    key, state = neutral_type
    player = 0
    team = state.team.replace(
        ability=state.team.ability.at[player, 0, 0].set(AbilityEnum.NATURAL_CURE)
                                 .at[player, 1, 0].set(AbilityEnum.ILLUSION),
        status=state.team.status.at[player, 0, 0].set(Status.BURN))
    state = state.replace(team=team, illusion_slot=state.illusion_slot.at[player].set(4),
                          hazards=state.hazards.replace(
                              stealth_rocks=state.hazards.stealth_rocks.at[player, 0].set(True)))
    with jax.disable_jit():
        swapped = swap_out(key, state, player, 1)
        np.testing.assert_array_equal(swapped.events.kind[:3], [EventKind.SWITCH, EventKind.STATUS, EventKind.HP])
        np.testing.assert_array_equal(swapped.events.apparent_slot[:3], [4, 4, 5])
        assert swapped.events.apparent_switch_to[0] == 5

        history = state.events
        near_full = history.replace(count=jnp.int32(history.data.shape[0] - 1))
        saturated = swap_out(key, state.replace(events=near_full), player, 1)
        assert saturated.events.count == history.data.shape[0]
        assert saturated.events.overflow
        assert saturated.events.kind[-1] == EventKind.SWITCH
        assert saturated.events.apparent_switch_to[-1] == 5

        gated = gate_events(state.replace(events=near_full), False)
        muted = swap_out(key, gated, player, 1)
        for actual, expected in zip(jax.tree.leaves(muted.events), jax.tree.leaves(gated.events), strict=True):
            np.testing.assert_array_equal(actual, expected)
        assert muted.active_index[player, 0] == 1


def test_forced_switch_keeps_preparation_and_entry_separate(neutral_type):
    """Blocked requests retain the key and successful requests defer hazards."""
    key, state = neutral_type
    player, target, slot = 0, 1, 2
    roster = state.roster.at[target].set(jnp.arange(6) == slot)
    team = state.team.replace(ability=state.team.ability.at[target, 0, 0].set(AbilityEnum.WIND_RIDER))
    with jax.disable_jit():
        next_key, blocked, request = prepare_forced_switch(key, state.replace(team=team, roster=roster), player)
        assert not request.enabled
        np.testing.assert_array_equal(jax.random.key_data(next_key), jax.random.key_data(key))
        np.testing.assert_array_equal(blocked.events.kind[:2], [EventKind.BOOST, EventKind.ABILITY])

        team = state.team.replace(current_hp=state.team.current_hp.at[target, slot, 0].set(1),
                                  ability=state.team.ability.at[target, slot, 0].set(AbilityEnum.DROUGHT))
        hazards = state.hazards.replace(stealth_rocks=state.hazards.stealth_rocks.at[target, 0].set(True))
        next_key, prepared, request = prepare_forced_switch(key, state.replace(team=team, roster=roster,
                                                                              hazards=hazards), player)
        assert request.enabled and request.slot == slot
        np.testing.assert_array_equal(jax.random.key_data(next_key), jax.random.key_data(jax.random.split(key, 3)[0]))
        assert prepared.events.count == 0
        result = execute_forced_switch(prepared, request)
        np.testing.assert_array_equal(result.events.kind[:3], [EventKind.SWITCH, EventKind.HP, EventKind.FAINT])
        assert result.active_field('current_hp', target)[0] == 0
        assert result.weather.weather == state.weather.weather


def test_pending_replacement_matches_sequential_live_writes(neutral_type):
    """Both entrants preserve SWITCH destinations, weather order and stale slots."""
    key, battle = neutral_type
    team = battle.team.replace(ability=battle.team.ability.at[0, 1, 0].set(AbilityEnum.DROUGHT)
                                                          .at[1, 1, 0].set(AbilityEnum.DRIZZLE))
    with jax.disable_jit():
        episode, _ = Battle(team).reset(key)
        episode = episode.replace(phase=jnp.int32(Phase.REPLACEMENT),
                                  acting_player_mask=jnp.ones(2, bool))
        actions = BattleAction.from_legacy(jnp.array([9, 9]))
        history = episode.event_history
        capacity = history.data.shape[0]
        for start, enabled in ((0, True), (capacity - 1, True), (capacity, True),
                               (capacity - 1, False)):
            seeded = history.replace(count=jnp.int32(start), overflow=jnp.bool_(False),
                                     apparent_switch_to=jnp.full_like(history.apparent_switch_to, -5))
            initial = episode.with_transition_events(gate_events(episode.battle.replace(events=seeded), enabled).events)
            expected, _ = replace_player(1, replace_player(0, (initial, actions)))
            expected = expected.replace(acting_player_mask=jnp.zeros(2, bool))
            result = replace_active(initial, actions)
            for actual, control in zip(jax.tree.leaves(result), jax.tree.leaves(expected), strict=True):
                if hasattr(actual, "dtype") and jax.dtypes.issubdtype(actual.dtype, jax.dtypes.prng_key):
                    actual, control = jax.random.key_data(actual), jax.random.key_data(control)
                np.testing.assert_array_equal(actual, control)
            if start == 0:
                np.testing.assert_array_equal(result.event_history.kind[:6],
                                              [EventKind.SWITCH, EventKind.ABILITY, EventKind.WEATHER] * 2)
                np.testing.assert_array_equal(result.event_history.apparent_switch_to[:6],
                                              [1, -5, -5, 1, -5, -5])


def test_replacement_revives_without_a_switch_row(neutral_type):
    """The revival branch restores the selected slot and skips the other side."""
    key, battle = neutral_type
    with jax.disable_jit():
        episode, _ = Battle(battle.team).reset(key)
        state = episode.battle
        team = state.team.replace(current_hp=state.team.current_hp.at[1, 1, 0].set(0),
                                  is_alive=state.team.is_alive.at[1, 1, 0].set(False))
        episode = episode.replace(battle=state.replace(team=team),
                                  phase=jnp.int32(Phase.REVIVAL),
                                  acting_player_mask=jnp.array([False, True]))
        actions = BattleAction.from_legacy(jnp.array([9, 9]))
        restored = replace_active(episode, actions)
        assert restored.battle.team.is_alive[1, 1, 0]
        assert restored.battle.team.current_hp[1, 1, 0] == team.max_hp[1, 1] // 2
        np.testing.assert_array_equal(restored.battle.active_index, state.active_index)
        np.testing.assert_array_equal(jax.random.key_data(restored.key), jax.random.key_data(episode.key))
        assert restored.event_history.count == episode.event_history.count
        assert not jnp.any(restored.acting_player_mask)

def test_switch_commit_compiles_for_mixed_gates(neutral_type):
    """The switch-sidecar scatter preserves non-switch rows under JIT and vmap."""
    _, state = neutral_type
    local = state.replace(events=empty_pending(2))
    local = emit(local, EventKind.SWITCH, 0, before=0, after=1, apparent_after=4)
    local = emit(local, EventKind.HP, 0, hp_change=-10)
    history = state.events.replace(apparent_switch_to=jnp.full_like(state.events.apparent_switch_to, -5))
    state = state.replace(events=history)
    lanes = jax.tree.map(lambda a, b: jnp.stack([a, b]),
                         gate_events(state, True).events, gate_events(state, False).events)
    append = partial(commit_pending, include_switches=True)
    result = jax.jit(jax.vmap(append, in_axes=(0, None)))(lanes, local.events)
    np.testing.assert_array_equal(result.count, [2, 0])
    np.testing.assert_array_equal(result.apparent_switch_to[:, :2], [[4, -5], [-5, -5]])
