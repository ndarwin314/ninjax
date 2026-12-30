"""Validate event donation ownership before compiling large battle stages."""
from functools import partial

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from tools.staged import staged_event_donation as donation
from tools.phase_six_a import Session
from unit_tests.battle.test_battle import neutral_type
from unit_tests.battle.test_core_separation import _assert_leaves_equal, _episode


def _increment(data):
    """Change one event row so the donated output cannot be forwarded as-is."""
    return data.at[0, 0].add(1)


@pytest.mark.parametrize('setting,expected', [('off', ()), ('data', ('data',)),
                                                ('all', donation.FIELDS)])
def test_selected_indices_match_one_live_event_record(neutral_type, setting, expected):
    """Find event payloads without selecting counters or unrelated array leaves."""
    key, battle = neutral_type
    episode = _episode(key, battle).separate_history()
    result = donation.indices((episode, key), setting)
    paths, _ = jax.tree_util.tree_flatten_with_path((episode, key))
    assert tuple(jax.tree_util.keystr(paths[i][0]).rsplit('.', 1)[-1] for i in result) == expected
    assert len(result) == len(set(result))
    if setting != 'off':
        with pytest.raises(ValueError, match='one live event'):
            donation.indices((episode, battle), setting)


@pytest.mark.parametrize('setting', ['data', 'all'])
@pytest.mark.parametrize('outer', [False, True])
def test_private_donated_payload_does_not_consume_caller(neutral_type, setting, outer):
    """Private copies survive actual JAX donation while the caller stays readable."""
    key, battle = neutral_type
    old = battle.events.replace(count=jnp.int32(4), overflow=jnp.bool_(True),
                                data=jnp.full_like(battle.events.data, 37),
                                apparent_slot=jnp.full_like(battle.events.apparent_slot, -4),
                                apparent_switch_to=jnp.full_like(battle.events.apparent_switch_to, 5))
    episode = _episode(key, battle.replace(events=old))
    if outer:
        episode = episode.separate_history()
    private = donation.copy_episode(episode, setting)
    jax.block_until_ready(private)
    executable = jax.jit(_increment, donate_argnums=(0,)).lower(private.event_history.data).compile()
    assert executable.memory_analysis().alias_size_in_bytes >= old.data.nbytes
    actual = jax.block_until_ready(executable(private.event_history.data))
    assert actual[0, 0] == 38
    np.testing.assert_array_equal(episode.event_history.data, old.data)
    _assert_leaves_equal(episode.event_history, old)
    np.testing.assert_array_equal(jax.random.key_data(episode.key), jax.random.key_data(key))


def test_modes_reject_invalid_settings(monkeypatch, neutral_type):
    """Invalid modes fail instead of silently choosing a different ownership policy."""
    key, battle = neutral_type
    episode = _episode(key, battle)
    for stage, variable in donation.ENVIRON.items():
        monkeypatch.setenv(variable, 'bad')
        with pytest.raises(ValueError):
            donation.mode(stage)
        monkeypatch.delenv(variable)
    with pytest.raises(ValueError):
        donation.copy_episode(episode, 'bad')
    assert donation.copy_episode(episode, 'off') is episode


def test_damage_retained_context_must_exclude_history(neutral_type):
    """A downstream context cannot retain a payload invalidated by donation."""
    key, battle = neutral_type
    episode = _episode(key, battle)
    leaves, tree = jax.tree.flatten((episode.core(), key, battle))
    donation.assert_context_is_core(tree, leaves)
    leaves, tree = jax.tree.flatten((episode, key, battle))
    with pytest.raises(ValueError, match='core-only'):
        donation.assert_context_is_core(tree, leaves)


def test_stage_pool_key_includes_donation_mode(monkeypatch):
    """A pooled executable cannot reuse a different buffer ownership contract."""
    monkeypatch.setenv(donation.ENVIRON['damage'], 'off')
    assert donation.stage_key('damage.base', 'damage') == 'damage.base'
    monkeypatch.setenv(donation.ENVIRON['damage'], 'data')
    assert donation.stage_key('damage.base', 'damage') == 'damage.base.donate-data'
    monkeypatch.setenv(donation.ENVIRON['damage'], 'all')
    assert donation.stage_key('damage.base', 'damage') == 'damage.base.donate-all'


def _use_both_inputs(first, second):
    """Return distinguishable values from both arguments."""
    return first + 1, second + 2


def test_duplicate_input_is_copied_before_donation():
    """Donating one repeated argument leaves its other live use readable."""
    original = jnp.arange(8, dtype=jnp.int32)
    values = donation.unique_inputs((original, original), (0,))
    assert values[1] is original
    assert values[0] is not original
    assert donation.unique_inputs((original, original), ()) == (original, original)
    function = jax.jit(_use_both_inputs, donate_argnums=(0,))
    first, second = jax.block_until_ready(function(*values))
    np.testing.assert_array_equal(first, np.arange(8) + 1)
    np.testing.assert_array_equal(second, np.arange(8) + 2)
    np.testing.assert_array_equal(original, np.arange(8))


def _run_owned_schedule(leaves, schedule, *, input_tree, annotate, audit):
    """Pass the same private event payload through two donating stages."""
    del annotate, audit
    state, action = input_tree.unflatten(leaves)
    _, queued, _ = schedule
    for _, stage in queued:
        payload = stage(state.event_history.data)
        battle = state.battle_with_writer().replace(events=state.event_history.replace(data=payload))
        state = state.store_battle(battle)
    return jax.tree.leaves((state, action))


@pytest.mark.parametrize('setting', ['data', 'all'])
@pytest.mark.parametrize('outer', [False, True])
def test_session_reuses_caller_inputs_across_donated_stages(monkeypatch, neutral_type, setting, outer):
    """Both stages consume private data and the next replay can reuse the caller."""
    monkeypatch.setenv(donation.ENVIRON['damage'], setting)
    monkeypatch.setenv(donation.ENVIRON['finish'], setting)
    key, battle = neutral_type
    events = battle.events.replace(data=jnp.full_like(battle.events.data, 31),
                                   count=jnp.int32(1), overflow=jnp.bool_(True))
    episode = _episode(key, battle.replace(events=events))
    if outer:
        episode = episode.separate_history()
    action = episode.pending_actions
    session = Session(None, jax, None)
    session.donation_modes = (setting, setting)
    session.tree = session.output_tree = jax.tree.structure((episode, action))
    donated = jax.jit(_increment, donate_argnums=(0,))
    session.compiled = ((), (('damage', donated), ('finish', donated)), ())
    session.schedule = (session.compiled,)
    session.flags = {}
    session.invoke = partial(_run_owned_schedule, input_tree=session.tree)

    first = jax.block_until_ready(session.step(episode, action, config=('A7', 1024)))
    second = jax.block_until_ready(session.step(episode, action, config=('A7', 1024)))
    for result in (first, second):
        assert int(result[0].event_history.data[0, 0]) == 33
        assert int(result[0].event_history.count) == 1
        assert bool(result[0].event_history.overflow)
        np.testing.assert_array_equal(jax.random.key_data(result[0].key), jax.random.key_data(key))
    np.testing.assert_array_equal(episode.event_history.data, events.data)
    _assert_leaves_equal(episode.event_history, events)
