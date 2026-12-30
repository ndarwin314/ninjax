"""Measure packed event overflow recovery on a reproducible 43-event step."""
import argparse
import json
import pickle
import time
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

from ninjax.battle.environment import Battle
from ninjax.battle.types import BattleAction
from ninjax.enums.abilities import AbilityEnum
from ninjax.enums.items import ItemEnum
from ninjax.records.events import CAPACITY, PACKED_EVENTS
from ninjax.teams.curated import load_sets, make_item_pool
from tools.event_recovery import _prefix, recover


def fixture():
    """Create the verified synthetic Stamina event-overflow decision."""
    sets = load_sets()
    mon = next(item for item in sets if item.species == 'Maushold')
    pool, _ = make_item_pool((mon, *sets[:5]), abilities=True)
    team = jax.tree.map(lambda value: jnp.stack((value, value)), pool)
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
    if int(after.battle.events.count) != CAPACITY or not bool(after.battle.events.overflow):
        raise AssertionError('The synthetic decision did not overflow')
    return state, action, after, timestep


def check_equal(actual, expected):
    """Compare every leaf including explicit PRNG key data."""
    for actual_leaf, expected_leaf in zip(jax.tree.leaves(actual), jax.tree.leaves(expected), strict=True):
        if jax.dtypes.issubdtype(actual_leaf.dtype, jax.dtypes.prng_key):
            actual_leaf = jax.random.key_data(actual_leaf)
            expected_leaf = jax.random.key_data(expected_leaf)
        np.testing.assert_array_equal(actual_leaf, expected_leaf)


def main():
    """Measure synchronized fallback time and verify every affected lane."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--width', type=int, default=16)
    parser.add_argument('--counts', type=int, nargs='+', default=[0, 1, 4])
    args = parser.parse_args()
    if CAPACITY not in (24, 32) or not PACKED_EVENTS:
        parser.error('Set NINJAX_BENCH_EVENT_CAPACITY to 24 or 32 and NINJAX_BENCH_PACKED_EVENTS=1')
    if args.width < 2 or any(n < 0 or n >= args.width for n in args.counts):
        parser.error('Counts must be nonnegative and smaller than width')
    args.output.mkdir(parents=True, exist_ok=False)
    with jax.default_device(jax.devices('cpu')[0]):
        base = fixture()
    device = jax.devices()[0]
    batch = jax.tree.map(lambda x: jnp.broadcast_to(jax.device_put(jnp.asarray(x), device),
                                                 (args.width, *jnp.shape(x))), base)
    jax.block_until_ready(batch)
    records = []
    for count in args.counts:
        indices = np.arange(count, dtype=np.int32)
        sidecar = args.output / f'replay-{count}.pickle'
        started = time.perf_counter()
        after, timestep, counts = recover(*batch, indices, sidecar)
        jax.block_until_ready((after, timestep))
        elapsed = time.perf_counter() - started
        np.testing.assert_array_equal(counts, np.full(count, 43))
        unaffected = count
        check_equal(jax.tree.map(lambda value: value[unaffected], (after, timestep)),
                    jax.tree.map(lambda value: value[unaffected], batch[2:]))
        if count:
            with sidecar.open('rb') as stream:
                saved = pickle.load(stream)
            np.testing.assert_array_equal(saved['indices'], indices)
            for index, full in enumerate(saved['results']):
                if int(full[0].battle.events.count) != 43 or bool(full[0].battle.events.overflow):
                    raise AssertionError('Fallback did not produce 43 complete events')
                check_equal(jax.tree.map(lambda value: value[index], (after, timestep)), _prefix(*full))
        records.append(dict(affected=count, seconds=elapsed, full_counts=counts.tolist()))
        (args.output / 'report.json').write_text(json.dumps({
            'width': args.width, 'device': device.device_kind, 'records': records}, indent=2) + '\n')
        print(json.dumps(records[-1]), flush=True)


if __name__ == '__main__':
    main()
