"""Low-memory checks for accumulated history outside the HP finish groups."""
from functools import partial

import jax
import jax.numpy as jnp
import numpy as np

from ninjax.battle import residuals
from ninjax.enums.abilities import AbilityEnum
from ninjax.enums.pokemon import Status
from ninjax.records.events import EventKind, emit, gate_events
from ninjax.side.updates import update_active_fields
from unit_tests.battle.test_battle import neutral_type


def _assert_parity(actual, expected):
    """Compare every state leaf, including the original event padding."""
    assert jax.tree.structure(actual) == jax.tree.structure(expected)
    for left, right in zip(jax.tree.leaves(actual), jax.tree.leaves(expected), strict=True):
        np.testing.assert_array_equal(left, right)


def test_group_commits_faint_reactions_before_later_damage(neutral_type, monkeypatch):
    """Leech Seed can faint a holder before later phases damage the survivor."""
    _, state = neutral_type
    with jax.disable_jit():
        state = update_active_fields(state, 0, current_hp=jnp.array([1]))
        state = update_active_fields(state, 1, ability=jnp.array([AbilityEnum.SOUL_HEART]),
                                     status=jnp.array([Status.BURN]))
        volatile = state.volatile_status
        effects = volatile.residuals.replace(leech_seed=volatile.residuals.leech_seed.at[0, 0].set(1))
        state = state.replace(volatile_status=volatile.replace(residuals=effects))
        history = state.events
        capacity = history.data.shape[0]
        group = residuals.ResidualHPGroup.AFTER_CURES
        order = jnp.array([0, 1], jnp.int32)
        for count, overflow, enabled in ((0, False, True), (capacity - 1, False, True),
                                         (capacity, True, True), (capacity - 1, False, False)):
            seeded = history.replace(count=jnp.int32(count), overflow=jnp.bool_(overflow),
                                     apparent_switch_to=jnp.full_like(history.apparent_switch_to, -5))
            lane = gate_events(state.replace(events=seeded), enabled)
            monkeypatch.setattr(residuals, '_PENDING_HP_GROUPS', False)
            expected = residuals.run_hp_residual_group(lane, order, group)
            monkeypatch.setattr(residuals, '_PENDING_HP_GROUPS', True)
            actual = residuals.run_hp_residual_group(lane, order, group)
            _assert_parity(actual, expected)
            _assert_parity(residuals.run_hp_residual_group(lane, order, jnp.int32(group)), expected)
            _assert_parity(residuals.run_hp_residuals(lane, residuals._HP_PHASE_GROUPS[group], order), expected)
            if count == 0:
                np.testing.assert_array_equal(actual.events.kind[:5], [
                    EventKind.HP, EventKind.FAINT, EventKind.ABILITY, EventKind.BOOST, EventKind.HP])
                np.testing.assert_array_equal(actual.events.target[:5], [0, 0, 1, 1, 1])
                assert not jnp.any(actual.pending_faints.pending)


        # A last-Pokémon faint ends the battle at its own checkpoint.
        terminal = state.replace(roster=state.roster.at[0].set(jnp.arange(6) == 0))
        monkeypatch.setattr(residuals, '_PENDING_HP_GROUPS', False)
        expected = residuals.run_hp_residual_group(terminal, order, group)
        monkeypatch.setattr(residuals, '_PENDING_HP_GROUPS', True)
        actual = residuals.run_hp_residual_group(terminal, order, group)
        _assert_parity(actual, expected)
        assert actual.winner == 1
        assert actual.active_field('current_hp', 1)[0] == terminal.active_field('current_hp', 1)[0]


def _fake_hp_phase(state, phase, order, *, phase_writer=False):
    """Write one ordered stand-in HP event per phase."""
    return emit(state, EventKind.HP, order[0], detail=phase)


def _fake_checkpoint(state):
    """Show the checkpoint runs directly after every selected phase."""
    return emit(state, EventKind.CONDITION, 0, detail=123)


def _run_group_flat(*leaves, tree):
    """Apply a packed batch of traced groups without placeholder Move values."""
    states, order, groups = jax.tree.unflatten(tree, leaves)
    apply = jax.vmap(residuals.run_hp_residual_group)(states, order, groups)
    return tuple(jax.tree.leaves(apply))


def test_dynamic_groups_compile_with_mixed_lanes(neutral_type, monkeypatch):
    """Compile real group loops with small phase and faint callbacks."""
    _, state = neutral_type
    monkeypatch.setattr(residuals, '_run_two_holder_hp_phase', _fake_hp_phase)
    monkeypatch.setattr(residuals, '_run_binding_and_salt_hp_phase', _fake_hp_phase)
    monkeypatch.setattr(residuals, 'resolve_faints', _fake_checkpoint)
    monkeypatch.setattr(residuals, '_PENDING_FINISH', False)
    states = jax.tree.map(lambda x: jnp.stack((x, x, x, x)), state)
    states = jax.vmap(gate_events)(states, jnp.array([True, True, False, True]))
    groups = jnp.arange(4, dtype=jnp.int32)
    order = jnp.array([[0, 1], [1, 0], [0, 1], [1, 0]], jnp.int32)
    leaves, tree = jax.tree.flatten((states, order, groups))
    try:
        results = []
        for enabled in (False, True):
            monkeypatch.setattr(residuals, '_PENDING_HP_GROUPS', enabled)
            residuals._run_dynamic_hp_residual_group.clear_cache()
            run = jax.jit(partial(_run_group_flat, tree=tree))
            results.append(run(*leaves))
    finally:
        residuals._run_dynamic_hp_residual_group.clear_cache()
    _assert_parity(*results)
    result = jax.tree.unflatten(jax.tree.structure(states), results[1])
    np.testing.assert_array_equal(result.events.count, [6, 12, 0, 2])
    np.testing.assert_array_equal(result.events.kind[1, :12], [EventKind.HP, EventKind.CONDITION] * 6)
    np.testing.assert_array_equal(result.events.detail[1, :12:2], residuals._HP_PHASE_GROUPS[1])
