"""Move and stat reflection through the shared singles hit paths."""
import jax
import jax.numpy as jnp
import pytest

from ninjax.enums.abilities import AbilityEnum as A
from ninjax.enums.field import Terrain, TerrainEnum
from ninjax.enums.items import ItemEnum as I
from ninjax.enums.moves import MoveFlags, ProtectionKind, SemiInvulnerability
from ninjax.enums.pokemon import StatEnum, Status, Type
from ninjax.moves.routing import _resolve_magic_bounce, move_not_drawn_in, prepare_hit_move
from ninjax.records.events import EventKind
from ninjax.records.hits import HitOutcome
from ninjax.side.stat_effects import stat_changes
from ninjax.side.updates import update_active_fields
from ninjax.teams.construction import make_move
from unit_tests.battle.test_battle import neutral_type
from unit_tests.reference.test_curated_moves import equip_move


@jax.jit
def reflection(key, state, player, move):
    """Prepare an execution and resolve its source before the accuracy step."""
    _, prepared = prepare_hit_move(key, state, player, move)
    return _resolve_magic_bounce(state, player, move, prepared)


@pytest.mark.parametrize('ability,item,protected,airborne,terrain,bounce', [
    (A.PRANKSTER, I.NONE, False, False, False, True),
    (A.MYCELIUM_MIGHT, I.NONE, False, False, False, False),
    (A.MYCELIUM_MIGHT, I.ABILITY_SHIELD, False, False, False, True),
    (A.NONE, I.NONE, True, False, False, False),
    (A.NONE, I.NONE, False, True, False, False),
    (A.PRANKSTER, I.NONE, False, False, True, False),
])
def test_bounce_checks_scoped_ability_and_try_hit_gates(neutral_type, ability, item, protected, airborne, terrain, bounce):
    """Prior protection gates and Ability Shield decide who attempts the move."""
    key, state = neutral_type
    state = update_active_fields(state, 1, ability=jnp.array([A.MAGIC_BOUNCE]), item=jnp.array([item]))
    state = update_active_fields(state, 0, ability=jnp.array([ability]))
    v = state.volatile_status
    state = state.replace(volatile_status=v.replace(
        continuation=v.continuation.replace(semi_invulnerability=v.continuation.semi_invulnerability.at[1, 0].set(
            SemiInvulnerability.AIRBORNE if airborne else SemiInvulnerability.NONE)),
        protection=v.protection.replace(protected=v.protection.protected.at[1, 0].set(protected),
            protection_kind=v.protection.protection_kind.at[1, 0].set(ProtectionKind.PROTECT))),
        terrain=Terrain(TerrainEnum.PSYCHIC if terrain else TerrainEnum.NONE, 5 if terrain else 0))
    move = make_move('Will-O-Wisp')
    out, actor, result = reflection(key, state, jnp.int32(0), move)
    assert actor == int(bounce)
    assert bool(result.move_flags[0] & MoveFlags.REFLECTED) == bounce
    if bounce:
        assert result.priority[0] == move.priority[0] and not result.ignore_ability[0]
        assert out.known_abilities[1, 0] == A.MAGIC_BOUNCE


@pytest.mark.parametrize('name', ['Toxic', 'Stealth Rock', 'Parting Shot', 'Roar'])
def test_bounce_retargets_moves_once(neutral_type, name):
    """Both sides can have Magic Bounce while the execution reflects once."""
    key, state = neutral_type
    state = equip_move(state, name, 1)
    for player in (0, 1):
        state = update_active_fields(state, player, ability=jnp.array([A.MAGIC_BOUNCE]))
    with jax.disable_jit():
        _, out = move_not_drawn_in(key, state, 1, 0, 0)
    events = out.events
    bounces = events.valid & (events.kind == EventKind.ABILITY) & (events.detail == A.MAGIC_BOUNCE)
    assert list(events.source[bounces]) == [0]
    if name == 'Toxic':
        assert list(out.active.status[:, 0]) == [Status.NONE, Status.TOXIC]
    elif name == 'Stealth Rock':
        assert list(out.hazards.stealth_rocks[:, 0]) == [False, True]
    elif name == 'Parting Shot':
        assert list(out.switch_requested) == [True, False]
        assert out.boosts.normal_boosts[1, StatEnum.ATTACK] == -1
    else:
        assert out.active_index[1, 0] != 0 and out.hit_results[0].actual_side == 1


def test_bounce_clears_prankster_provenance(neutral_type):
    """A bounced Prankster status can reach its original Dark-type user."""
    key, state = neutral_type
    state = equip_move(state, 'Thunder Wave')
    state = update_active_fields(state, 0, ability=jnp.array([A.PRANKSTER]),
                                 type_list=jnp.array([Type.DARK, Type.NONE]))
    state = update_active_fields(state, 1, ability=jnp.array([A.MAGIC_BOUNCE]))
    with jax.disable_jit():
        _, out = move_not_drawn_in(key, state, 0, 0, 0)
    assert out.hit_results[0].outcome == HitOutcome.HIT
    assert out.active_field('status', 0)[0] == Status.PARALYZE


stage_drop = jax.jit(stat_changes)


@pytest.mark.parametrize('source,other_ability,hp,cap,replied,retained', [
    (0, A.NONE, 100, 0, -1, 0),
    (0, A.MIRROR_ARMOR, 100, 0, -1, 0),
    (0, A.CLEAR_BODY, 100, 0, 0, 0),
    (0, A.NONE, 0, 0, 0, 0),
    (0, A.NONE, 100, -6, 0, -6),
    (-1, A.NONE, 100, 0, 0, -1),
])
def test_mirror_armor_routes_only_an_eligible_opposing_drop(neutral_type, source, other_ability, hp, cap, replied, retained):
    """A reflected candidate visits the source's protections once."""
    _, state = neutral_type
    state = update_active_fields(state, 0, ability=jnp.array([other_ability]), current_hp=jnp.array([hp]))
    state = update_active_fields(state, 1, ability=jnp.array([A.MIRROR_ARMOR]))
    boosts = state.boosts.normal_boosts.at[1, StatEnum.ATTACK].set(cap)
    state = state.replace(boosts=state.boosts.replace(normal_boosts=boosts))
    out = stage_drop(state, jnp.int32(1), jnp.array([StatEnum.ATTACK]), jnp.array([-1]), True,
                     source=jnp.int32(source))
    assert list(out.boosts.normal_boosts[:, StatEnum.ATTACK]) == [replied, retained]
