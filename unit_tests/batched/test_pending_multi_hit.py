"""Parity for isolated multi-hit event blocks and overflow recovery."""
from functools import partial

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from ninjax.moves import multi_hit
from ninjax.teams.construction import make_move
from ninjax.records.events import EventKind, emit
from tools import phase_six_damage
from unit_tests.battle.test_battle import neutral_type


def _run_public(key, state, player, move):
    """Return the public damaging-move transition for one lane."""
    return multi_hit.resolve_multi_hit(key, state, player, move)


def _run_staged(key, state, player, move):
    """Exercise the A7 first-hit and continuation boundary."""
    carry = phase_six_damage.start_hit_sequence(key, state, player, move)
    carry = phase_six_damage.continue_hit_sequence(carry, player, move)
    return phase_six_damage.finish_hit_sequence(carry, player, move)


def _assert_same(actual, expected):
    """Compare state, key, every event row and untouched storage."""
    assert jax.tree.structure(actual) == jax.tree.structure(expected)
    for result, reference in zip(jax.tree.leaves(actual), jax.tree.leaves(expected), strict=True):
        if jax.dtypes.issubdtype(result.dtype, jax.dtypes.prng_key):
            result, reference = jax.random.key_data(result), jax.random.key_data(reference)
        np.testing.assert_array_equal(result, reference)


def _record_hit(args, *, index, attacker_idx, **unused):
    """Exercise real loop control with deterministic writes and a changed key."""
    key, state, hits = args
    # Only the first lane overflows a one-slot block. The other must keep its
    # original hit progression and cannot pick up the replay lane's rows.
    state = emit(state, EventKind.HP, 1-attacker_idx, detail=index + 10,
                 enabled=(attacker_idx == 0) | (index == 0))
    return jax.random.split(key)[0], state, hits + 1


def _keep_result(state, *unused):
    """Keep the loop result visible without compiling unrelated move endings."""
    return state


@pytest.mark.jit
@pytest.mark.parametrize('runner', [_run_public, _run_staged])
@pytest.mark.parametrize('pending_capacity', [1, 16])
def test_pending_multihit_parity(neutral_type, monkeypatch, runner, pending_capacity):
    """Preserve ordered rows and keys with normal and forced recovery paths."""
    monkeypatch.setattr(multi_hit, '_attempt_multi_hit', _record_hit)
    monkeypatch.setattr(multi_hit, 'finish_damaging_move', _keep_result)
    monkeypatch.setattr(phase_six_damage, 'finish_damaging_move', _keep_result)
    key, state = neutral_type
    move = make_move('Surging Strikes').replace(base_power=jnp.array([2]))
    events = state.events.replace(count=jnp.int32(1),
                                  apparent_switch_to=jnp.arange(state.events.data.shape[0]),
                                  data=state.events.data.at[0].set(7))
    state = state.replace(events=events)
    keys = jax.random.split(key, 2)
    states = jax.tree.map(lambda x: jnp.stack((x, x)), state)
    players = jnp.array([0, 1], jnp.int32)
    monkeypatch.setattr(multi_hit, '_PENDING_HITS', False)
    expected = jax.jit(jax.vmap(partial(runner, move=move)))(keys, states, players)
    monkeypatch.setattr(multi_hit, '_PENDING_HITS', True)
    monkeypatch.setattr(multi_hit, '_PENDING_HIT_CAPACITY', pending_capacity)
    actual = jax.jit(jax.vmap(partial(runner, move=move)))(keys, states, players)
    _assert_same(actual, expected)
    np.testing.assert_array_equal(actual[1].events.count, [4, 2])
