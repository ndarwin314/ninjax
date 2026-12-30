"""Position-owned Future Sight and Doom Desire behavior."""
import jax
import jax.numpy as jnp
import pytest

from ninjax.battle.field import step_field
from ninjax.enums.abilities import AbilityEnum
from ninjax.enums.pokemon import FormEnum, Type
from ninjax.moves.delayed import _impact, schedule_delayed_attack
from ninjax.side.updates import update_active_fields
from ninjax.teams.construction import make_move
from unit_tests.battle.test_battle import neutral_type


field = jax.jit(step_field)
impact = jax.jit(_impact)


@pytest.mark.parametrize('name', ['Future Sight', 'Doom Desire'])
def test_future_hit_tracks_position_and_original_caster(neutral_type, name):
    """The scheduled hit follows a target switch and keeps its source slot."""
    key, state = neutral_type
    move = make_move(name)
    state, success = schedule_delayed_attack(state, 0, move)
    assert success
    state, duplicate = schedule_delayed_attack(state, 0, move)
    assert not duplicate
    state = state.replace(active_index=state.active_index.at[0, 0].set(1).at[1, 0].set(1))
    before = state.active.current_hp[1, 0]
    key, state = field(key, state)
    key, state = field(key, state)
    assert state.active.current_hp[1, 0] == before
    _, state = field(key, state)
    assert state.active.current_hp[1, 0] < before
    assert state.delayed_attacks.turns[1, 0] == 0


def test_future_sight_respects_impact_immunity(neutral_type):
    """Dark typing gained after scheduling prevents the future Psychic hit."""
    key, state = neutral_type
    state, _ = schedule_delayed_attack(state, 0, make_move('Future Sight'))
    state = update_active_fields(state, 1, type_list=jnp.array([Type.DARK, Type.NONE]))
    before = state.active.current_hp[1, 0]
    for _ in range(3):
        key, state = field(key, state)
    assert state.active.current_hp[1, 0] == before


@pytest.mark.parametrize('switched', [False, True])
def test_future_sight_keeps_filter_against_mold_breaker(neutral_type, switched):
    """The delayed payload leaves Filter effective with either caster position."""
    key, state = neutral_type
    state = update_active_fields(state, 0, ability=jnp.array([AbilityEnum.MOLD_BREAKER]))
    state = update_active_fields(state, 1, type_list=jnp.array([Type.FIGHTING, Type.NONE]))
    if switched:
        state = state.replace(active_index=state.active_index.at[0, 0].set(1))
    filtered = update_active_fields(state, 1, ability=jnp.array([AbilityEnum.FILTER]))
    _, plain = impact(key, state, 1, jnp.int32(0), jnp.int32(248))
    _, reduced = impact(key, filtered, 1, jnp.int32(0), jnp.int32(248))
    assert reduced.hit_results[0].damage < plain.hit_results[0].damage


def test_future_ko_retains_benched_source_identity(neutral_type):
    """A future knockout records its original caster rather than the replacement."""
    key, state = neutral_type
    state = state.replace(active_index=state.active_index.at[0, 0].set(1))
    state = update_active_fields(state, 1, current_hp=jnp.array([1]))
    _, state = impact(key, state, 1, jnp.int32(0), jnp.int32(248))
    assert state.pending_faints.pending[1]
    assert state.pending_faints.source[1] == 0
    assert state.pending_faints.source_slot[1] == 0
    assert state.active_index[0, 0] == 1


def test_future_hit_breaks_mimikyu_disguise(neutral_type):
    """Disguise takes the delayed hit and applies only its own HP penalty."""
    key, state = neutral_type
    state = update_active_fields(state, 1, species=jnp.array([778]), ability=jnp.array([AbilityEnum.DISGUISE]))
    previous = state.active_field('current_hp', 1)[0]
    _, state = impact(key, state, 1, jnp.int32(0), jnp.int32(248))
    assert state.active_field('form', 1)[0] == FormEnum.MIMIKYU_BUSTED
    assert previous - state.active_field('current_hp', 1)[0] == state.active_stats(1)[0] // 8
