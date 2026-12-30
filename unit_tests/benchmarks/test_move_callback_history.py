"""Low-memory parity for move callbacks that buffer event history."""
from functools import partial

import jax
import jax.numpy as jnp
import numpy as np

from ninjax.enums.abilities import AbilityEnum
from ninjax.enums.items import ItemEnum
from ninjax.enums.moves import LockedMoveKind
from ninjax.enums.pokemon import Status
from ninjax.moves import effects, finalization, status
from ninjax.moves.locked import update_lock
from ninjax.records.events import EventKind, gate_events
from ninjax.records.hits import HitOutcome, HitRecipient, record_hit
from ninjax.side.item_effects import _steal_item, steal_item
from ninjax.side.updates import update_active_fields
from ninjax.teams.construction import make_move
from tools.benchmark_staged_step import finish_dispatch
from unit_tests.battle.test_battle import neutral_type


def _check_all_leaves(actual, expected):
    """Check state, keys and untouched event padding."""
    assert jax.tree.structure(actual) == jax.tree.structure(expected)
    for left, right in zip(jax.tree.leaves(actual), jax.tree.leaves(expected), strict=True):
        if jax.dtypes.issubdtype(left.dtype, jax.dtypes.prng_key):
            left, right = jax.random.key_data(left), jax.random.key_data(right)
        np.testing.assert_array_equal(left, right)


def _history_cases(state):
    """Supply empty, saturated, near-full and disabled event writers."""
    history = state.events
    capacity = history.data.shape[0]
    for count, overflow, enabled in ((0, False, True), (capacity - 1, False, True),
                                     (capacity, True, True), (capacity - 1, False, False)):
        seeded = history.replace(count=jnp.int32(count), overflow=jnp.bool_(overflow),
                                 apparent_switch_to=jnp.full_like(history.apparent_switch_to, -5),
                                 data=jnp.full_like(history.data, -9))
        yield gate_events(state.replace(events=seeded), enabled)


def test_full_finalization_preserves_self_stages_and_both_thefts(neutral_type):
    """Pickpocket precedes Magician and both transfers follow self stages."""
    _, state = neutral_type
    state = update_active_fields(state, 0, ability=jnp.array([AbilityEnum.MAGICIAN]),
                                 item=jnp.array([ItemEnum.LIFE_ORB]))
    state = update_active_fields(state, 1, ability=jnp.array([AbilityEnum.PICKPOCKET]))
    move = make_move('Close Combat')
    state = record_hit(state, 0, 1, HitOutcome.HIT, HitRecipient.POKEMON, 10)
    defender = state.active[1]
    with jax.disable_jit():
        for lane in _history_cases(state):
            actual = finalization.finish_damaging_move(lane, 0, move, 10, defender)
            expected = finalization._finish_damaging_move(lane, 0, move, 10, defender)
            _check_all_leaves(actual, expected)
            assert actual.active_field('current_hp', 0)[0] == lane.active_field('current_hp', 0)[0]
            if lane.events.count == 0:
                np.testing.assert_array_equal(actual.events.kind[:2], [EventKind.BOOST, EventKind.BOOST])
                np.testing.assert_array_equal(actual.events.detail[jnp.array([5, 9])],
                                              [AbilityEnum.PICKPOCKET, AbilityEnum.MAGICIAN])


def test_pending_cleanup_and_received_white_herb(neutral_type):
    """Retain item reaction rows and failed-attempt cleanup under saturation."""
    _, state = neutral_type
    negative = state.boosts.normal_boosts.at[:, 1:].set(-2)
    state = state.replace(boosts=state.boosts.replace(normal_boosts=negative))
    state = update_active_fields(state, 1, item=jnp.array([ItemEnum.WHITE_HERB]))
    state = record_hit(state, 0, 1, HitOutcome.MISS)
    move = make_move('Steel Beam')
    with jax.disable_jit():
        for lane in _history_cases(state):
            expected = _steal_item(lane, recipient=0, holder=1, item=ItemEnum.WHITE_HERB)
            _check_all_leaves(steal_item(lane, 0, 1), expected)
            assert jnp.all(expected.boosts.normal_boosts[0] == 0)
            expected = finalization._finish_attempt(lane, 0, move)
            _check_all_leaves(finalization.finish_attempt(lane, 0, move), expected)
            assert jnp.all(expected.boosts.normal_boosts[1] == 0)


def test_status_dispatch_preserves_teatime_holder_order(neutral_type):
    """Compare the outer status writer against the direct berry handler."""
    key, state = neutral_type
    for player in (0, 1):
        state = update_active_fields(state, player, current_hp=jnp.array([20]),
                                     item=jnp.array([ItemEnum.LUM_BERRY]), status=jnp.array([Status.BURN]),
                                     ability=jnp.array([AbilityEnum.CHEEK_POUCH]))
    volatile = state.volatile_status
    state = state.replace(volatile_status=volatile.replace(
        confusion_turns=jnp.full_like(volatile.confusion_turns, 2)))
    apply = partial(status._status_move_effects, attacker_idx=0, move=make_move('Teatime'),
                    stat_index=0, boost_value=0)
    with jax.disable_jit():
        for lane in _history_cases(state):
            expected = status._teatime(lane, player=0)
            _check_all_leaves(apply(key, lane), (key, expected))
            if lane.events.count == 0:
                np.testing.assert_array_equal(expected.events.kind[:8],
                                              [EventKind.ITEM, EventKind.STATUS, EventKind.CONDITION, EventKind.HP] * 2)
                np.testing.assert_array_equal(expected.events.target[:8], [0] * 4 + [1] * 4)

def test_secondary_reflection_preserves_order_and_key(neutral_type):
    """Keep Mirror Armor and the resulting Defiant response in the same slot."""
    key, state = neutral_type
    state = update_active_fields(state, 0, ability=jnp.array([AbilityEnum.DEFIANT]))
    state = update_active_fields(state, 1, ability=jnp.array([AbilityEnum.MIRROR_ARMOR]))
    move = make_move('Acid Spray')
    with jax.disable_jit():
        for lane in _history_cases(state):
            actual_key, actual = effects.secondary_effects(key, lane, 0, move)
            expected_key, _ = jax.random.split(key)
            expected_key, expected = effects._apply_secondary_slot(
                0, (expected_key, lane), slots=jnp.array([0]), player=0, target=1,
                target_allowed=True, move=move, ability=AbilityEnum.MIRROR_ARMOR,
                target_raised=False)
            _check_all_leaves((actual_key, actual), (expected_key, expected))
            if lane.events.count == 0:
                np.testing.assert_array_equal(actual.events.kind[:3],
                                              [EventKind.ABILITY, EventKind.BOOST, EventKind.BOOST])
                np.testing.assert_array_equal(actual.events.target[:3], [1, 0, 0])

def test_staged_lock_cleanup_matches_direct_callback(neutral_type):
    """Finish a continuing rampage and preserve the ordered Lum reaction."""
    key, state = neutral_type
    state = update_active_fields(state, 0, item=jnp.array([ItemEnum.LUM_BERRY]))
    state = record_hit(state, 0, 1, HitOutcome.HIT, HitRecipient.POKEMON, 10)
    move = make_move('Outrage')
    volatile = state.volatile_status
    continuation = volatile.continuation
    locked = continuation.locked
    locked = locked.replace(kind=locked.kind.at[0, 0].set(LockedMoveKind.RAMPAGE),
                            move_id=locked.move_id.at[0, 0].set(move.identifier[0]),
                            turns_left=locked.turns_left.at[0, 0].set(1))
    state = state.replace(volatile_status=volatile.replace(
        continuation=continuation.replace(locked=locked)))
    with jax.disable_jit():
        for lane in _history_cases(state):
            expected = update_lock(key, lane, 0, move, jnp.bool_(True))
            actual = finish_dispatch(key, lane, 0, jnp.bool_(True), move, move,
                                     jnp.bool_(False), jnp.bool_(False), jnp.bool_(True))
            _check_all_leaves(actual, expected)
            if lane.events.count == 0:
                np.testing.assert_array_equal(actual[1].events.kind[:3],
                                              [EventKind.CONDITION, EventKind.ITEM, EventKind.CONDITION])
