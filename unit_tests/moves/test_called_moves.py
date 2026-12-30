"""Called moves and the singles Instruct action queue."""
import jax
import jax.numpy as jnp

from ninjax.battle.actions import step_move
from ninjax.battle.environment import Battle
from ninjax.battle.terastallization import terastallize
from ninjax.enums.pokemon import StatEnum, Type
from ninjax.records.events import EventKind
from ninjax.records.hits import HitOutcome
from ninjax.side.updates import add_boosts, update_active_fields
from unit_tests.battle.test_battle import neutral_type
from unit_tests.reference.test_curated_moves import equip_move


step_compiled = jax.jit(step_move)


def test_copycat_calls_opponent_move_without_mutating_own_slot(neutral_type):
    """Copycat repeats a previous opponent attack and only spends its own PP."""
    key, state = neutral_type
    state = equip_move(state, 'Tackle', player=1)
    state = equip_move(state, 'Copycat')
    key, state = step_compiled(key, state, 1, 0, False, False)
    before = state.active.current_hp[1, 0]
    pp = state.active_move_field('current_pp', 0)[0, 0]
    key, out = step_compiled(key, state, 0, 0, False, False)
    assert out.active.current_hp[1, 0] < before
    assert out.active.moves.identifier[0, 0, 0] == 383
    assert out.active.moves.current_pp[0, 0, 0] == pp - 1


def test_copycat_fails_without_history(neutral_type):
    """An empty last-move record fails without altering either Pokémon's HP."""
    key, state = neutral_type
    state = equip_move(state, 'Copycat')
    _, out = step_compiled(key, state, 0, 0, False, False)
    assert out.hit_results[0].outcome == HitOutcome.FAILED
    assert jnp.array_equal(out.active.current_hp, state.active.current_hp)


def test_copycat_releases_an_off_bank_charge(neutral_type):
    """A called Fly keeps its own move metadata and releases without paying PP twice."""
    key, state = neutral_type
    state = equip_move(equip_move(state, 'Fly', player=1), 'Copycat')
    key, state = step_compiled(key, state, 1, 0, False, False)
    key, state = step_compiled(key, state, 1, 0, False, True)
    key, state = step_compiled(key, state, 0, 0, False, False)
    assert state.volatile_status.continuation.charging_move_id[0, 0] == 19
    before = state.active.current_hp[1, 0]
    pp = state.active_move_field('current_pp', 0)[0, 0]
    _, out = step_compiled(key, state, 0, 0, False, True)
    assert out.active.current_hp[1, 0] < before
    assert out.active_move_field('current_pp', 0)[0, 0] == pp
    assert out.active_move_field('identifier', 0)[0, 0] == 383


def test_metronome_is_keyed_and_preserves_the_user_bank(neutral_type):
    """Identical keys choose the same supported move and spend only Metronome PP."""
    key, state = neutral_type
    state = equip_move(state, 'Metronome')
    _, out = step_compiled(key, state, 0, 0, False, False)
    _, again = step_compiled(key, state, 0, 0, False, False)
    chosen = out.volatile_status.called_move.called_move_id[0, 0]
    assert chosen not in (0, 118)
    assert chosen == again.volatile_status.called_move.called_move_id[0, 0]
    expected = state.active_move_field('current_pp', 0).at[0, 0].add(-1)
    assert jnp.array_equal(out.active_move_field('current_pp', 0), expected)


def test_instruct_uses_remaining_pp_before_the_ordinary_action(neutral_type):
    """A faster Instruct repeats the target's last move before its committed choice."""
    key, state = neutral_type
    state = equip_move(equip_move(state, 'Instruct'), 'Tackle', player=1)
    moves = state.team.moves.replace(current_pp=state.team.moves.current_pp.at[1, 0, 0, 0].set(1))
    env = Battle(state.team.replace(moves=moves))
    # This integration case checks queue timing through the public API. The
    # focused move tests above compile the shared move dispatcher.
    with jax.disable_jit():
        episode, _ = env.reset(key)
        battle = add_boosts(episode.battle_with_writer(), 0, StatEnum.SPEED, 6)
        v = battle.volatile_status
        battle = battle.replace(volatile_status=v.replace(move_history=v.move_history.replace(
            last_move_id=v.move_history.last_move_id.at[1, 0].set(33))))
    episode = episode.store_battle(battle)
    actions = jnp.array([0, 0])
    with jax.disable_jit():
        episode, step = env.step(episode, actions)
    assert not step.extras['invalid_action']
    assert episode.battle.active_move_field('current_pp', 1)[0, 0] == 0
    events = episode.event_history.unpack()
    attempted = events.valid & (events.kind == EventKind.MOVE)
    assert events.detail[attempted].tolist() == [689, 33]


def test_stellar_type_bonus_is_spent_by_the_first_hit(neutral_type):
    """An ordinary Stellar user deals more damage before spending its type bonus."""
    key, state = neutral_type
    state = equip_move(state, 'Tackle')
    state = update_active_fields(state, 0, type_list=jnp.array([Type.NORMAL, Type.NONE]),
                                 tera_type=jnp.array([Type.STELLAR]))
    state = terastallize(state, 0)
    _, boosted = step_compiled(key, state, 0, 0, False, False)
    assert boosted.stellar_used[0, 0, Type.NORMAL - 1]
    _, ordinary = step_compiled(key, state.replace(stellar_used=boosted.stellar_used), 0, 0, False, False)
    assert boosted.hit_results[0].damage > ordinary.hit_results[0].damage > 0
