"""Compare compact move-slot mechanics against the existing battle layout."""

import pickle

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from ninjax.enums.abilities import AbilityEnum
from ninjax.enums.items import ItemEnum
from ninjax.moves.execution import _remember_executed_move, _sample_called_move, continuation_move
from ninjax.moves.multi_hit import _HIT_LOOP_INVARIANT_FIELDS, _restore_hit_loop_state
from ninjax.side.form_effects import held_crowned_form
from ninjax.side.property_effects import _pack_bank, copy_move, restore_move_bank, transform
from ninjax.side.updates import update_active_fields
from ninjax.teams.catalogue_state import compact_battle, expand_battle
from ninjax.teams.construction import make_move
from ninjax.teams.move_catalogue import build_catalogue
from tools.benchmark_staged_step import finish_call, prepare_call
from tools.phase_six_damage import EXTRA_INVARIANTS, reduced_state
from unit_tests.battle.test_battle import neutral_type
from unit_tests.reference.test_curated_moves import equip_move


@pytest.fixture(scope='module')
def move_catalogue():
    """Include the neutral test team's synthetic definition in the catalogue."""
    _, state = neutral_type.__wrapped__()
    return build_catalogue(state.team.moves)


def assert_same_battle(legacy, compact):
    """Expand the compact snapshots and compare every battle-state leaf."""
    left, left_tree = jax.tree.flatten(legacy)
    right, right_tree = jax.tree.flatten(expand_battle(compact))
    assert left_tree == right_tree
    for expected, actual in zip(left, right, strict=True):
        np.testing.assert_array_equal(np.asarray(actual), np.asarray(expected))


@pytest.mark.parametrize('player', [0, 1])
def test_transform_restores_copied_bank(neutral_type, move_catalogue, player):
    """Transform copies both sides symmetrically and restores saved slots."""
    _, original = neutral_type
    original = equip_move(original, 'Transform', player)
    original = equip_move(original, 'Hydro Pump', 1 - player)
    compact = compact_battle(original, move_catalogue)

    legacy, legacy_ok = transform(original, player)
    compact, compact_ok = transform(compact, player)
    assert bool(legacy_ok) and bool(compact_ok)
    assert_same_battle(legacy, compact)
    assert legacy.active_moves(player, 0).current_pp[0] == 5

    legacy = restore_move_bank(legacy, player)
    compact = restore_move_bank(compact, player)
    assert_same_battle(legacy, compact)
    assert legacy.active_moves(player, 0).identifier[0] == 144


@pytest.mark.parametrize(('caller', 'identifier'), [('Mimic', 102), ('Sketch', 166)])
def test_copy_move_preserves_slot_and_history(neutral_type, move_catalogue, caller, identifier):
    """Mimic restores its original while Sketch retains the copied move."""
    _, original = neutral_type
    original = equip_move(equip_move(original, caller), 'Hydro Pump', 1)
    history = original.volatile_status.move_history
    history = history.replace(last_move_id=history.last_move_id.at[1, 0].set(
        make_move('Hydro Pump').identifier[0]))
    original = original.replace(volatile_status=original.volatile_status.replace(move_history=history))
    compact = compact_battle(original, move_catalogue)

    legacy, legacy_ok = copy_move(original, 0, identifier)
    compact, compact_ok = copy_move(compact, 0, identifier)
    assert bool(legacy_ok) and bool(compact_ok)
    assert_same_battle(legacy, compact)
    assert legacy.active_moves(0, 0).current_pp[0] == 5

    if caller == 'Mimic':
        # A second temporary replacement must retain the first saved original.
        legacy, legacy_ok = transform(legacy, 0)
        compact, compact_ok = transform(compact, 0)
        assert bool(legacy_ok) and bool(compact_ok)
        assert_same_battle(legacy, compact)

    legacy = restore_move_bank(legacy, 0)
    compact = restore_move_bank(compact, 0)
    assert_same_battle(legacy, compact)
    expected_id = identifier if caller == 'Mimic' else make_move('Hydro Pump').identifier[0]
    assert legacy.active_moves(0, 0).identifier[0] == expected_id


@pytest.mark.parametrize(('species', 'item', 'identifier'), [
    (888, ItemEnum.RUSTED_SWORD, 781),
    (889, ItemEnum.RUSTED_SHIELD, 782),
])
def test_crowned_form_preserves_synthetic_fields(neutral_type, move_catalogue, species, item, identifier):
    """Crowned conversion retains the exact patched Iron Head definition."""
    _, original = neutral_type
    original = equip_move(original, 'Iron Head')
    original = update_active_fields(original, 0, species=jnp.array([species]), item=jnp.array([item]))
    compact = compact_battle(original, move_catalogue)

    legacy = held_crowned_form(original, 0)
    compact = held_crowned_form(compact, 0)
    assert_same_battle(legacy, compact)
    move = compact.active_moves(0, 0)
    assert move.identifier[0] == identifier
    assert move.base_power[0] == 100
    assert move.current_pp[0] == move.max_pp[0] == 8
    assert move.secondaries.probabilities[0] == 0


def test_custom_slot_and_empty_history(neutral_type, move_catalogue):
    """Do not collapse synthetic ID zero, empty team slots and missing history."""
    _, battle = neutral_type
    compact = compact_battle(battle, move_catalogue)
    custom = compact.active_move_slots(0, 0)
    empty = custom.from_id(jnp.array([0]))
    history = compact.last_executed_move
    assert len({int(s.row[0]) for s in (custom, empty, history)}) == 3
    assert custom.identifier[0] == empty.identifier[0] == history.identifier[0] == 0
    assert custom.resolve().base_power[0] == 80
    assert all(not np.any(x) for x in jax.tree.leaves(history.resolve()))
    changed = battle.active_moves(0, 0).replace(base_power=jnp.array([81]))
    with pytest.raises(ValueError, match='not in catalogue'):
        move_catalogue.encode(changed)
    with pytest.raises(ValueError):
        custom.from_id(jnp.array([-1]))


def test_history_and_bound_release(neutral_type, move_catalogue):
    """Preserve an off-bank Fly record independently of its caller's slot."""
    _, battle = neutral_type
    fly = make_move('Fly').replace(current_pp=jnp.array([3]))
    volatile = battle.volatile_status
    called = volatile.called_move.replace(continuation_slot=volatile.called_move.continuation_slot.at[0, 0].set(0))
    battle = battle.replace(volatile_status=volatile.replace(called_move=called),
                            last_executed_move=_pack_bank(fly),
                            called_continuations=battle.called_continuations.at[0].set(_pack_bank(fly)))
    compact = compact_battle(battle, move_catalogue)
    assert_same_battle(battle, compact)
    released = jax.jit(continuation_move)(compact, 0, 19, 0)
    assert released.identifier[0] == 19 and released.current_pp[0] == 3
    cleared = compact.replace(event_context=compact.event_context.replace(move_id=jnp.int32(-1)))
    cleared = jax.jit(_remember_executed_move)(cleared, compact.active_move_slots(0, 0))
    assert cleared.last_executed_move.row[0] == 0
    assert cleared.called_continuations.identifier[0, 0] == 19


def test_metronome_preserves_draw_and_payload(neutral_type, move_catalogue):
    """Metronome must sample the legacy candidate order and advance the same key."""
    key, battle = neutral_type
    compact = compact_battle(battle, move_catalogue)
    expected_key, expected = _sample_called_move(key, battle, reference=battle.active_moves(0, 0))
    actual_key, chosen = jax.jit(_sample_called_move)(
        key, compact, reference=compact.active_move_slots(0, 0))
    np.testing.assert_array_equal(jax.random.key_data(expected_key), jax.random.key_data(actual_key))
    for left, right in zip(jax.tree.leaves(expected), jax.tree.leaves(chosen.resolve()), strict=True):
        np.testing.assert_array_equal(left, right)


def _stage_called_move(key, battle):
    """Exercise the compiled staged runner on both sides of the dispatch boundary."""
    key, battle, call = prepare_call(key, battle, 0, 0, jnp.bool_(False), jnp.bool_(False))
    selected, ready, _, _, install, called, slot, original, old_move, old_override = call
    installed = battle.active_move_field('identifier', 0)[0, 0]
    key, battle = finish_call(key, battle, 0, selected, ready, install, called, slot, original,
                              old_move, old_override, jnp.bool_(False))
    return key, battle, installed


def test_staged_copycat_restores_post_pressure_pp(neutral_type, move_catalogue):
    """The caller pays Pressure once and the off-bank move remains in history."""
    key, battle = neutral_type
    battle = equip_move(battle, 'Copycat')
    battle = update_active_fields(battle, 1, ability=jnp.array([AbilityEnum.PRESSURE]))
    battle = battle.replace(last_executed_move=_pack_bank(make_move('Tackle')))
    before = battle.active_move_field('current_pp', 0)[0, 0]
    run = jax.jit(_stage_called_move)
    key1, reference, installed = run(key, battle)
    key2, compact, chosen = run(key, compact_battle(battle, move_catalogue))
    assert installed == chosen == make_move('Tackle').identifier[0]
    assert compact.active_move_field('identifier', 0)[0, 0] == 383
    assert compact.active_move_field('current_pp', 0)[0, 0] == before - 1
    assert compact.last_executed_move.identifier[0] == installed
    np.testing.assert_array_equal(jax.random.key_data(key1), jax.random.key_data(key2))
    assert_same_battle(reference, compact)


def test_worker_roundtrip_and_reduced_hit_state(neutral_type, move_catalogue):
    """Overflow-worker results and reduced A7 carries retain compatible row mappings."""
    _, battle = neutral_type
    compact = compact_battle(battle, move_catalogue)
    replay = pickle.loads(pickle.dumps(compact, protocol=5))
    assert replay.team.moves.catalogue is not move_catalogue
    assert not replay.team.moves.catalogue.rows.base_power.flags.writeable
    merged = jax.tree.map(lambda _, value: value, compact, replay)
    fields = _HIT_LOOP_INVARIANT_FIELDS + EXTRA_INVARIANTS
    invariants = merged.team.moves, {name: getattr(merged, name) for name in fields}
    restored = _restore_hit_loop_state(reduced_state(merged, EXTRA_INVARIANTS), invariants)
    assert_same_battle(battle, restored)
