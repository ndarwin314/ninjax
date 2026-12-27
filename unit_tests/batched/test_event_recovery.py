"""Check recovery of a real overflowing public battle decision."""
import os
from pathlib import Path
import subprocess
import sys

SCRIPT = r"""
import pickle
import sys
import jax
import jax.numpy as jnp
import numpy as np
from ninjax.teams.curated import load_sets, make_item_pool
from ninjax.enums.abilities import AbilityEnum
from ninjax.enums.items import ItemEnum
from ninjax.battle.environment import Battle
from ninjax.battle.types import BattleAction
from ninjax.tree import stack
from tools.event_recovery import recover, _prefix

sets = load_sets()
maushold = next(s for s in sets if s.species == 'Maushold')
pool, _ = make_item_pool((maushold, *sets[:5]), abilities=True)
team = jax.tree.map(lambda x: jnp.stack([x, x]), pool)
team = team.replace(item=team.item.at[:, 0, 0].set(ItemEnum.WIDE_LENS))
env = Battle(team)
state, _ = env.reset(jax.random.key(7))
battle = state.battle
boosts = battle.boosts.replace(
    normal_boosts=battle.boosts.normal_boosts.at[:, 1].set(-6).at[:, 2].set(-2),
    acc_boosts=battle.boosts.acc_boosts.at[:, 0].set(2))
battle = battle.replace(team=battle.team.replace(
    ability=battle.team.ability.at[:, 0, 0].set(AbilityEnum.STAMINA)))
state = state.replace(battle=battle.replace(boosts=boosts))
action = BattleAction.from_legacy(jnp.array([0, 0]))
with jax.disable_jit():
    after, timestep = env.step(state, action)
assert int(after.battle.events.count) == 32
assert bool(after.battle.events.overflow)
batch_state, batch_action, batch_after, batch_timestep = (
    stack([tree]) for tree in (state, action, after, timestep))
fixed, observed, counts = recover(batch_state, batch_action, batch_after, batch_timestep,
                                  [0], sys.argv[1])
assert counts.tolist() == [43]
with open(sys.argv[1], 'rb') as stream:
    saved = pickle.load(stream)
assert saved['indices'].tolist() == [0]
full_state, full_timestep = saved['results'][0]
assert int(full_state.battle.events.count) == 43
assert not bool(full_state.battle.events.overflow)
expected = _prefix(full_state, full_timestep)
actual = jax.tree.map(lambda x: x[0], (fixed, observed))
for x, y in zip(jax.tree.leaves(actual), jax.tree.leaves(expected), strict=True):
    if jax.dtypes.issubdtype(x.dtype, jax.dtypes.prng_key):
        x, y = jax.random.key_data(x), jax.random.key_data(y)
    np.testing.assert_array_equal(x, y)
assert bool(fixed.battle.events.overflow[0])
"""


def test_real_overflow_recovers_full_events(tmp_path):
    """Recover the 43-row synthetic Stamina battle from its 32-row input."""
    env = os.environ.copy()
    env.update(NINJAX_BENCH_EVENT_CAPACITY='32', NINJAX_BENCH_PACKED_EVENTS='1',
               JAX_PLATFORMS='cpu', JAX_ENABLE_COMPILATION_CACHE='false')
    result = subprocess.run([sys.executable, '-c', SCRIPT, str(tmp_path / 'events.pkl')],
                            cwd=Path(__file__).resolve().parents[2], env=env,
                            capture_output=True, text=True, timeout=900, check=False)
    assert result.returncode == 0, result.stdout + result.stderr
