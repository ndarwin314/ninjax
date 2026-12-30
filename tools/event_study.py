"""Play seeded Showdown team pairs through Ninjax and measure event occupancy."""
import argparse
from collections import Counter
import json
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

from ninjax.battle.environment import Battle
from ninjax.battle.types import BattleAction, Transformation
from ninjax.enums.moves import MoveType
from ninjax.records.events import CAPACITY, RECORD_EVENTS
from ninjax.teams.curated import make_item_pool, parse_sets


POLICIES = ('uniform', 'damage', 'switch', 'status', 'mixed')
SCHEDULE = POLICIES + ('uniform',) * 5 + ('damage',) * 4 + ('switch', 'status', 'mixed') * 2


def project(record):
    """Preserve Showdown party order and report unsupported mechanics."""
    sides = [parse_sets(team) for team in record['teams']]
    if record['format'] != 'gen9randombattle' or list(map(len, sides)) != [6, 6]:
        raise ValueError('Expected two six-member Gen 9 random teams')
    pool, reports = make_item_pool(sides[0] + sides[1], abilities=True)
    teams = jax.tree.map(lambda x: x.reshape(2, 6, *x.shape[1:]), pool)
    return teams, [r for r in reports if r['moves'] or r['item'] or r['ability']]


def choose(rng, policy, mask, status, power):
    """Sample one legal column, honoring replacement, continuation and waiting."""
    legal = np.flatnonzero(mask)
    if not legal.size:
        raise ValueError('Empty legal mask')
    if policy == 'uniform' or legal.size == 1:
        return int(rng.choice(legal))
    switches = legal[(legal >= 8) & (legal < 14)]
    moves = legal[legal < 5]
    if not moves.size:
        return int(rng.choice(legal))
    if switches.size and rng.random() < {'switch': .7, 'mixed': .15, 'damage': .05, 'status': .05}[policy]:
        return int(rng.choice(switches))
    if 4 in moves or policy == 'switch':
        return int(rng.choice(moves))
    prefer_status = policy == 'status' or (policy == 'mixed' and rng.random() < .3)
    preferred = moves[status[moves] == prefer_status]
    if not preferred.size or rng.random() < .1:
        return int(rng.choice(moves))
    if not prefer_status:
        preferred = preferred[power[preferred] == power[preferred].max()]
    return int(rng.choice(preferred))


def actions(rng, policy, state, timestep):
    """Use each side's own active move data and the public decision masks."""
    legal = np.asarray(timestep.extras['legal_action_mask'])
    tera = np.asarray(timestep.extras['tera_action_mask'])
    status = np.asarray(state.battle.active_move_field('move_type'))[..., 0] == MoveType.STATUS
    power = np.asarray(state.battle.active_move_field('base_power'))[..., 0]
    ids = np.array([choose(rng, policy, legal[i], status[i], power[i]) for i in range(2)])
    transform = tera[np.arange(2), ids] & (rng.random(2) < .1)
    return BattleAction.from_legacy(jnp.asarray(ids, jnp.int32)).replace(
        transformation=jnp.asarray(transform * int(Transformation.TERA), jnp.int32))


def play(record, policy, step, limit):
    """Play one pairing and retain the action trace for high-count replay."""
    teams, omissions = project(record)
    seed, game = record['seed'], record['game']
    rng = np.random.default_rng([seed, game, POLICIES.index(policy)])
    state, timestep = Battle(teams).reset(jax.random.fold_in(jax.random.key(seed), game))
    trace = []
    for _ in range(limit):
        action = actions(rng, policy, state, timestep)
        state, timestep = step(state, action)
        if bool(timestep.extras['invalid_action']):
            raise RuntimeError(f'Invalid action in game {game}, step {len(trace)}')
        events = state.battle.events
        trace.append(dict(actions=action.encode().tolist(), tera=action.transformation.tolist(),
                          count=int(events.count), overflow=bool(events.overflow)))
        if bool(events.overflow) or bool(timestep.last()):
            break
    return dict(game=game, seed=seed, revision=record['revision'], policy=policy,
                omissions=omissions, trace=trace, turns=int(state.turn),
                complete=bool(timestep.last()) and not bool(events.overflow))


def summarize(counts):
    """Count decisions exceeding each candidate, including saturated rows."""
    return dict(decisions=sum(counts.values()), histogram=dict(sorted(counts.items())),
                maximum=max(counts, default=0),
                exceeding={c: sum(n for k, n in counts.items() if k > c)
                           for c in (16, 24, 32, 40, 48, 64)})


def main():
    """Stream games to JSONL and emit per-policy and pooled occupancy."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('teams', type=Path)
    parser.add_argument('output', type=Path)
    parser.add_argument('--policy', choices=POLICIES + ('schedule', 'all'), default='schedule')
    parser.add_argument('--limit', type=int, default=1000)
    parser.add_argument('--smoke', action='store_true', help='Play one eager decision per game')
    options = parser.parse_args()
    if CAPACITY != 128 or not RECORD_EVENTS or options.limit < 1:
        parser.error('Use 128-slot recording and a positive decision limit')
    step = Battle().step if options.smoke else jax.jit(Battle().step)
    counts = {p: Counter() for p in POLICIES}
    options.output.mkdir(parents=True, exist_ok=False)
    with options.teams.open() as source, (options.output / 'games.jsonl').open('w') as out:
        for line in source:
            record = json.loads(line)
            policy = SCHEDULE[record['game'] % len(SCHEDULE)] if options.policy == 'schedule' else options.policy
            for name in POLICIES if policy == 'all' else (policy,):
                with jax.disable_jit(options.smoke):
                    result = play(record, name, step, 1 if options.smoke else options.limit)
                print(json.dumps(result), file=out, flush=True)
                if result['trace'][-1]['overflow'] or (not options.smoke and not result['complete']):
                    raise RuntimeError(f"Overflow or decision limit in game {record['game']}, {name}")
                counts[name].update(row['count'] for row in result['trace'])
    pooled = sum(counts.values(), Counter())
    if not pooled:
        parser.error('No games supplied')
    report = dict(smoke=options.smoke, pooled=summarize(pooled),
                  policies={p: summarize(c) for p, c in counts.items() if c})
    (options.output / 'summary.json').write_text(json.dumps(report, indent=2) + '\n')


if __name__ == '__main__':
    main()
