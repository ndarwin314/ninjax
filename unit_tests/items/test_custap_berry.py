"""Queue-time Custap Berry consumption and fractional move ordering."""
import jax
import jax.numpy as jnp
import pytest

from ninjax.battle.environment import Battle
from ninjax.battle.scheduler import _queue_actions, _refresh_action_abilities
from ninjax.battle.residuals import ResidualHPPhase, run_hp_residuals
from ninjax.battle.switching import swap_out
from ninjax.battle.types import ActionType, BattleAction
from ninjax.enums.abilities import AbilityEnum as A
from ninjax.enums.items import ItemEnum as I
from ninjax.enums.pokemon import StatEnum, Status
from ninjax.records.events import Cause, EventKind
from ninjax.side.item_effects import force_eat_berry, is_berry
from ninjax.side.faint_effects import direct_faint, resolve_faints
from ninjax.side.hp_effects import pay_hp_cost, take_damage_value
from ninjax.side.updates import update_active_fields
from unit_tests.battle.test_battle import neutral_type
from unit_tests.reference.test_curated_moves import equip_move


queue = jax.jit(_queue_actions)


def scenario(key, state, *, player=0, name='Tackle', foe_move='Tackle'):
    """Build a battle with the holder slower than its opponent."""
    target = 1 - player
    state = equip_move(state, name, player)
    state = equip_move(state, foe_move, target)
    state = update_active_fields(state, player, item=jnp.array([I.CUSTAP_BERRY]))
    boosts = state.boosts.normal_boosts.at[player, StatEnum.SPEED].set(-6)
    boosts = boosts.at[target, StatEnum.SPEED].set(6)
    state = state.replace(boosts=state.boosts.replace(normal_boosts=boosts))
    battle = Battle(state.team)
    episode, _ = battle.reset(key)
    return battle, episode.store_battle(state)


def attacks():
    """Return the first move choice for both players."""
    return BattleAction(jnp.zeros(2, jnp.int32), jnp.full(2, ActionType.ATTACK, jnp.int32))


@pytest.mark.parametrize('player', [0, 1])
@pytest.mark.parametrize('below', [False, True])
def test_quarter_hp_threshold_and_public_eating(neutral_type, player, below):
    """Custap enters the queue at or below one quarter and records the eaten item."""
    key, state = neutral_type
    _, episode = scenario(key, state, player=player)
    maximum = episode.battle.active_stats(player)[0]
    hp = maximum // 4 + (0 if below else 1)
    episode = episode.store_battle(update_active_fields(episode.battle_with_writer(), player, current_hp=jnp.array([hp])))
    out = queue(episode, attacks())
    assert (out.order[0] == player) == below
    assert (out.battle.active_field('item', player)[0] == I.NONE) == below
    assert bool(out.battle.ate_berry[player, 0]) == below
    assert out.battle.consumed_items[player, 0] == (I.CUSTAP_BERRY if below else I.NONE)


@pytest.mark.parametrize('ability,foe,magic,embargo,hp_fraction,expected', [
    (A.NONE, A.NONE, 0, 0, 4, True),
    (A.GLUTTONY, A.NONE, 0, 0, 2, True),
    (A.NONE, A.NONE, 0, 0, 2, False),
    (A.GLUTTONY, A.NEUTRALIZING_GAS, 0, 0, 2, False),
    (A.NONE, A.UNNERVE, 0, 0, 4, False),
    (A.NONE, A.NONE, 3, 0, 4, False),
    (A.NONE, A.NONE, 0, 3, 4, False),
    (A.KLUTZ, A.NONE, 0, 0, 4, False),
])
def test_threshold_and_suppression(neutral_type, ability, foe, magic, embargo, hp_fraction, expected):
    """Gluttony changes the threshold only while effective, and item gates apply."""
    key, state = neutral_type
    _, episode = scenario(key, state)
    state = episode.battle_with_writer()
    hp = state.active_stats(0)[0] // hp_fraction
    state = update_active_fields(state, 0, ability=jnp.array([ability]), current_hp=jnp.array([hp]))
    state = update_active_fields(state, 1, ability=jnp.array([foe]))
    v = state.volatile_status
    state = state.replace(magic_room_duration=jnp.int32(magic),
                          volatile_status=v.replace(embargo_turns=v.embargo_turns.at[0, 0].set(embargo)))
    out = queue(episode.store_battle(state), attacks())
    assert bool(out.battle.active_field('item', 0)[0] == I.NONE) == expected
    assert (out.order[0] == 0) == expected


@pytest.mark.parametrize('gas_exit', ['switch', 'faint'])
def test_gluttony_restarts_after_gas_only_on_damage(neutral_type, gas_exit):
    """Gas ending clears Gluttony's threshold until a later damage event."""
    key, state = neutral_type
    _, episode = scenario(key, state)
    state = episode.battle_with_writer()
    hp = state.active_stats(0)[0] // 2
    state = update_active_fields(state, 0, current_hp=jnp.array([hp]), ability=jnp.array([A.GLUTTONY]))
    state = update_active_fields(state, 1, ability=jnp.array([A.NEUTRALIZING_GAS]))
    if gas_exit == 'switch':
        state = swap_out(key, state, 1, 1)
    else:
        before = state
        state = resolve_faints(direct_faint(state, 1, 0, Cause.MOVE))
        state = _refresh_action_abilities(before, state)
    assert state.ability[0, 0] == A.GLUTTONY
    assert state.volatile_status.ability_state.gluttony_gas_ended[0, 0]
    episode = episode.store_battle(state)
    out = queue(episode, attacks())
    assert out.battle.active_field('item', 0)[0] == I.CUSTAP_BERRY
    # Explicit HP costs bypass the reference Damage event.
    state = pay_hp_cost(state, 0, jnp.array([1]))
    assert state.volatile_status.ability_state.gluttony_gas_ended[0, 0]
    no_loss = take_damage_value(state, 0, jnp.array([0]), True, source=1)
    assert not no_loss.volatile_status.ability_state.gluttony_gas_ended[0, 0]
    state = take_damage_value(state, 0, jnp.array([1]), True, source=1)
    assert not state.volatile_status.ability_state.gluttony_gas_ended[0, 0]
    out = queue(episode.store_battle(state), attacks())
    assert out.battle.active_field('item', 0)[0] == I.NONE


@pytest.mark.parametrize('gas_first', [False, True])
def test_gluttony_damage_order_after_residual_gas_faint(neutral_type, gas_first):
    """A later poison callback restores the threshold after Gas ends."""
    key, state = neutral_type
    _, episode = scenario(key, state)
    state = episode.battle_with_writer()
    hp = state.active_stats(0)[0] // 2
    state = update_active_fields(state, 0, current_hp=jnp.array([hp]),
                                 ability=jnp.array([A.GLUTTONY]), status=jnp.array([Status.POISON]))
    state = update_active_fields(state, 1, current_hp=jnp.array([1]),
                                 ability=jnp.array([A.NEUTRALIZING_GAS]), status=jnp.array([Status.POISON]))
    order = jnp.array([1, 0] if gas_first else [0, 1])
    state = run_hp_residuals(state, (ResidualHPPhase.POISON,), order)
    assert state.active_field('current_hp', 1)[0] == 0
    assert bool(state.volatile_status.ability_state.gluttony_gas_ended[0, 0]) != gas_first
    out = queue(episode.store_battle(state), attacks())
    assert bool(out.battle.active_field('item', 0)[0] == I.NONE) == gas_first


@pytest.mark.parametrize('move,expected', [('Calm Mind', False), ('Tackle', True)])
def test_mycelium_might_skips_status_moves(neutral_type, move, expected):
    """Mycelium Might cannot spend Custap on a Status choice."""
    key, state = neutral_type
    _, episode = scenario(key, state, name=move)
    hp = episode.battle.active_stats(0)[0] // 4
    state = update_active_fields(episode.battle_with_writer(), 0, current_hp=jnp.array([hp]), ability=jnp.array([A.MYCELIUM_MIGHT]))
    out = queue(episode.store_battle(state), attacks())
    assert (out.battle.active_field('item', 0)[0] == I.NONE) == expected
    assert (out.order[0] == 0) == expected


def test_suppressed_mycelium_might_allows_custap_status(neutral_type):
    """Neutralizing Gas removes the Mycelium Might exception."""
    key, state = neutral_type
    _, episode = scenario(key, state, name='Calm Mind')
    hp = episode.battle.active_stats(0)[0] // 4
    state = update_active_fields(episode.battle_with_writer(), 0, current_hp=jnp.array([hp]), ability=jnp.array([A.MYCELIUM_MIGHT]))
    state = update_active_fields(state, 1, ability=jnp.array([A.NEUTRALIZING_GAS]))
    out = queue(episode.store_battle(state), attacks())
    assert out.order[0] == 0
    assert out.battle.active_field('item', 0)[0] == I.NONE


@pytest.mark.parametrize('trick_room,foe_move,expected_first', [
    (False, 'Tackle', 0), (True, 'Tackle', 0), (False, 'Quick Attack', 1),
])
def test_fractional_priority_respects_integer_brackets_and_trick_room(neutral_type, trick_room, foe_move, expected_first):
    """Custap beats Speed, while a higher integer priority still takes precedence."""
    key, state = neutral_type
    _, episode = scenario(key, state, foe_move=foe_move)
    hp = episode.battle.active_stats(0)[0] // 4
    state = update_active_fields(episode.battle_with_writer(), 0, current_hp=jnp.array([hp]))
    state = state.replace(trick_room_duration=jnp.int32(4 if trick_room else 0))
    if trick_room:
        boosts = state.boosts.normal_boosts.at[0, StatEnum.SPEED].set(6).at[1, StatEnum.SPEED].set(-6)
        state = state.replace(boosts=state.boosts.replace(normal_boosts=boosts))
    out = queue(episode.store_battle(state), attacks())
    assert out.order[0] == expected_first
    assert out.battle.active_field('item', 0)[0] == I.NONE


@pytest.mark.parametrize('action_type,action_index', [
    (ActionType.ATTACK, 4), (ActionType.CONTINUED, 0),
])
def test_forced_struggle_and_recharge_consume_custap(neutral_type, action_type, action_index):
    """Both synthetic forced choices still trigger FractionalPriority."""
    key, state = neutral_type
    _, episode = scenario(key, state)
    hp = episode.battle.active_stats(0)[0] // 4
    state = update_active_fields(episode.battle_with_writer(), 0, current_hp=jnp.array([hp]), ability=jnp.array([A.MYCELIUM_MIGHT]))
    v = state.volatile_status
    state = state.replace(volatile_status=v.replace(continuation=v.continuation.replace(
        recharging=v.continuation.recharging.at[0, 0].set(action_type == ActionType.CONTINUED))))
    actions = BattleAction(jnp.array([action_index, 0]), jnp.array([action_type, ActionType.ATTACK]))
    out = queue(episode.store_battle(state), actions)
    assert out.order[0] == 0
    assert out.battle.active_field('item', 0)[0] == I.NONE


def test_both_users_eat_before_speed_tiebreak(neutral_type):
    """Each move callback consumes its holder's berry before Speed breaks the tie."""
    key, state = neutral_type
    _, episode = scenario(key, state)
    state = episode.battle_with_writer()
    for player in (0, 1):
        state = update_active_fields(state, player, current_hp=jnp.array([state.active_stats(player)[0] // 4]),
                                     item=jnp.array([I.CUSTAP_BERRY]))
    out = queue(episode.store_battle(state), attacks())
    assert out.order[0] == 1
    assert jnp.all(out.battle.active_field('item') == I.NONE)
    assert jnp.all(out.battle.ate_berry[:, 0])


def test_forced_eating_has_no_future_queue_bonus(neutral_type):
    """A berry eaten outside FractionalPriority cannot affect the next order."""
    key, state = neutral_type
    _, episode = scenario(key, state)
    state = force_eat_berry(episode.battle_with_writer(), 0)
    assert is_berry(I.CUSTAP_BERRY) and state.ate_berry[0, 0]
    out = queue(episode.store_battle(state), attacks())
    assert out.order[0] == 1


@pytest.mark.parametrize('ability', [A.CHEEK_POUCH, A.CUD_CHEW, A.UNBURDEN])
def test_eating_runs_item_and_ability_lifecycle(neutral_type, ability):
    """Custap uses the ordinary eaten-berry path for holder reactions."""
    key, state = neutral_type
    _, episode = scenario(key, state)
    maximum = episode.battle.active_stats(0)[0]
    hp = maximum // 4
    state = update_active_fields(episode.battle_with_writer(), 0, current_hp=jnp.array([hp]), ability=jnp.array([ability]))
    out = queue(episode.store_battle(state), attacks()).battle
    assert out.ate_berry[0, 0] and out.consumed_items[0, 0] == I.CUSTAP_BERRY
    if ability == A.CHEEK_POUCH:
        assert out.active_field('current_hp', 0)[0] == hp + maximum // 3
    if ability == A.CUD_CHEW:
        assert out.volatile_status.ability_state.cud_chew_item[0, 0] == I.CUSTAP_BERRY
    if ability == A.UNBURDEN:
        assert out.volatile_status.ability_state.unburden[0, 0]


def test_switch_choice_does_not_eat(neutral_type):
    """A switch has no move FractionalPriority callback."""
    key, state = neutral_type
    _, episode = scenario(key, state)
    hp = episode.battle.active_stats(0)[0] // 4
    state = update_active_fields(episode.battle_with_writer(), 0, current_hp=jnp.array([hp]))
    actions = BattleAction(jnp.array([1, 0]), jnp.array([ActionType.SWITCH, ActionType.ATTACK]))
    out = queue(episode.store_battle(state), actions)
    assert out.order[0] == 0
    assert out.battle.active_field('item', 0)[0] == I.CUSTAP_BERRY


def test_public_step_consumes_before_actions(neutral_type):
    """An ordinary public step uses the same queue-time item ordering."""
    key, state = neutral_type
    battle, episode = scenario(key, state)
    hp = episode.battle.active_stats(0)[0] // 4
    episode = episode.store_battle(update_active_fields(episode.battle_with_writer(), 0, current_hp=jnp.array([hp])))
    with jax.disable_jit():
        out, timestep = battle.step(episode, attacks())
    assert not timestep.extras['invalid_action']
    assert out.battle.active_field('item', 0)[0] == I.NONE
    events = out.event_history
    consumed = events.valid & (events.kind == EventKind.ITEM) & (events.detail == I.CUSTAP_BERRY)
    moves = events.valid & (events.kind == EventKind.MOVE)
    assert jnp.argmax(consumed) < jnp.argmax(moves)
    assert events.source[jnp.argmax(moves)] == 0
