"""Illusion projects a temporary public identity while preserving private state."""
import jax.numpy as jnp

from ninjax.battle.environment import Battle
from ninjax.battle.terastallization import terastallize
from ninjax.battle.types import BattleParams, InformationMode
from ninjax.enums.abilities import AbilityEnum
from ninjax.enums.items import ItemEnum
from ninjax.enums.pokemon import Type
from ninjax.knowledge import remember_item
from ninjax.records.events import EventKind, emit
from ninjax.side.illusion import break_illusion, record_public_moves, start_illusion, switch_party_order
from unit_tests.battle.test_battle import neutral_type


def test_illusion_observation_and_event_snapshot(neutral_type):
    """Opponent slot and event history follow appearance at emission time."""
    key, battle = neutral_type
    team = battle.team.replace(
        species=battle.team.species.at[0, 0, 0].set(571).at[0, 5, 0].set(25),
        ability=battle.team.ability.at[0, 0, 0].set(AbilityEnum.ILLUSION))
    env = Battle(team, BattleParams(information_mode=InformationMode.HIDDEN))
    episode, first = env.reset(key)
    assert first.observation.active.slot[1, 1] == 5
    assert not first.observation.team.hp_known[1, 1, 0]
    disguised = record_public_moves(episode.battle_with_writer(), 0, 0, jnp.array([33, 0, 0, 0]),
        jnp.array([True, False, False, False]), jnp.bool_(True))
    disguised = remember_item(disguised, 0, ItemEnum.LEFTOVERS)
    appearance = env.observe(episode.replace(battle=disguised))
    assert appearance.team.moves[1, 1, 5, 0] == 33
    assert not appearance.team.moves_known[1, 1, 0, 0]
    assert appearance.team.item[1, 1, 5] == ItemEnum.LEFTOVERS
    assert not appearance.team.item_known[1, 1, 0]
    disguised = emit(disguised, EventKind.MOVE, 0, detail=1)
    disguised = break_illusion(disguised, 0)
    episode = episode.store_battle(disguised).replace(revealed=episode.revealed.at[0, 0].set(True))
    observed = env.observe(episode)
    assert observed.active.slot[1, 1] == 0
    assert observed.transitions.slot[1, 0] == 5
    assert observed.transitions.slot[0, 0] == 0
    assert observed.team.species[0, 0, 0] == 571
    assert observed.team.ability[1, 1, 0] == AbilityEnum.ILLUSION
    assert observed.team.moves[1, 1, 0, 0] == 33
    assert not observed.team.moves_known[1, 1, 5, 0]
    assert observed.team.item[1, 1, 0] == ItemEnum.LEFTOVERS
    assert not observed.team.item_known[1, 1, 5]


def test_disguise_selection_skips_unavailable_slots(neutral_type):
    """Choose the last living participating party member after the user."""
    _, state = neutral_type
    team = state.team.replace(ability=state.team.ability.at[0, 0, 0].set(AbilityEnum.ILLUSION),
        current_hp=state.team.current_hp.at[0, 5, 0].set(0))
    state = state.replace(team=team, roster=state.roster.at[0, 4].set(False))
    assert start_illusion(state, 0).illusion_slot[0] == 3


def test_party_order_swaps_active_and_incoming_slots(neutral_type):
    """Switching moves the former lead into the incoming party position."""
    _, state = neutral_type
    state = switch_party_order(state, 0, 5)
    assert jnp.array_equal(state.party_order[0], jnp.array([5, 1, 2, 3, 4, 0]))
    state = switch_party_order(state, 0, 2)
    assert jnp.array_equal(state.party_order[0], jnp.array([2, 1, 5, 3, 4, 0]))


def test_illusion_uses_live_party_order(neutral_type):
    """A former lead remains the last appearance after switching from slot five."""
    _, state = neutral_type
    state = state.replace(team=state.team.replace(
        ability=state.team.ability.at[0, 5, 0].set(AbilityEnum.ILLUSION)))
    state = state.replace(active_index=state.active_index.at[0, 0].set(5))
    state = switch_party_order(state, 0, 5)
    assert start_illusion(state, 0).illusion_slot[0] == 0


def test_tera_user_cannot_disguise_as_ogerpon(neutral_type):
    """A Terastallized Illusion user cannot copy an Ogerpon appearance."""
    _, state = neutral_type
    team = state.team.replace(
        ability=state.team.ability.at[0, 0, 0].set(AbilityEnum.ILLUSION),
        species=state.team.species.at[0, 5, 0].set(1017),
        is_terastallized=state.team.is_terastallized.at[0, 0, 0].set(True))
    assert start_illusion(state.replace(team=team), 0).illusion_slot[0] == -1


def test_tera_type_follows_the_apparent_slot(neutral_type):
    """A public Tera declaration keeps the real slot hidden during Illusion."""
    key, state = neutral_type
    team = state.team.replace(
        ability=state.team.ability.at[0, 0, 0].set(AbilityEnum.ILLUSION),
        tera_type=state.team.tera_type.at[0, 0, 0].set(Type.FIRE))
    env = Battle(team, BattleParams(information_mode=InformationMode.HIDDEN))
    episode, _ = env.reset(key)
    observed = env.observe(episode.store_battle(terastallize(episode.battle_with_writer(), 0)))
    assert observed.team.tera_type[1, 1, 5] == Type.FIRE
    assert observed.team.is_terastallized[1, 1, 5]
    assert not observed.team.tera_type_known[1, 1, 0]
