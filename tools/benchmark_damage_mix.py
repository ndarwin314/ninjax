"""Benchmark the same 90/10 damage workload with different batch layouts."""
import argparse
from functools import partial
import gc
import hashlib
from pathlib import Path
import random
import resource
from threading import Thread
from time import perf_counter

import jax
import jax.numpy as jnp
import numpy as np

from ninjax.enums.abilities import AbilityEnum
from ninjax.enums.items import ItemEnum
from ninjax.enums.moves import HitRule, SecondaryEffectType
from ninjax.enums.pokemon import Status, Type
from ninjax.moves.multi_hit import do_damaging_move
from ninjax.pokemon import Pokemon
from ninjax.records.events import Cause, EventBuffer, EventKind, INT_FIELDS, unpack_data
from ninjax.records.hits import HitOutcome
from ninjax.side.state import BattleState, EventContext
from ninjax.teams.construction import make_move
from ninjax.tree import stack
from tools.benchmark_execution import _report, _watch_rss
from tools.compile_profile import graph_counts
from tools.execution_benchmark import _instrumentation, _latency, _profile_execution


SINGLE_HIT = ("Tackle", "Tri Attack", "Drain Punch", "Body Slam", "Ice Beam",
              "Knock Off", "Surf", "U-turn", "Thunderbolt")
OTHER_HIT_SEQUENCES = ("Double Kick", "Double Hit", "Bullet Seed", "Rock Blast", "Triple Axel",
                       "Surging Strikes", "Beat Up", "Population Bomb", "Icicle Spear", "Population Bomb")


def batch_layouts(batch_size, seed):
    """Arrange identical lanes into even, shuffled, and grouped batches."""
    singles = range(9 * batch_size)
    others = range(9 * batch_size, 10 * batch_size)
    grouped = list(range(10 * batch_size))
    shuffled = grouped.copy()
    random.Random(seed).shuffle(shuffled)
    even = []
    for batch in range(10):
        start = batch * batch_size
        stop = start + batch_size
        other_start = start // 10
        other_stop = stop // 10
        even.extend(singles[start - other_start:stop - other_stop])
        even.extend(others[other_start:other_stop])
    layouts = {"even": even, "shuffled": shuffled, "grouped": grouped}
    return {name: [order[i:i + batch_size] for i in range(0, len(order), batch_size)]
            for name, order in layouts.items()}


def fixtures(batch_size):
    """Make each move, acting player, hit-count policy, and key dynamic."""
    other_count = len(OTHER_HIT_SEQUENCES)
    names = SINGLE_HIT * batch_size + tuple(OTHER_HIT_SEQUENCES[i * other_count // batch_size]
                                            for i in range(batch_size))
    catalogue = {name: make_move(name) for name in dict.fromkeys(names)}
    for name, move in catalogue.items():
        is_single_hit = int(move.hit_rule[0]) == HitRule.SINGLE and int(move.identifier[0]) != 251
        if is_single_hit != (name in SINGLE_HIT):
            raise ValueError(f"Unexpected hit-count policy for {name}")
    default_moves = stack([catalogue[name] for name in SINGLE_HIT[:4]])
    mon = Pokemon(type_list=jnp.int32([Type.NORMAL, Type.NONE]), moves=default_moves)
    side = stack([mon] * 6)
    base = BattleState(team=stack([side, side])).with_writer(EventBuffer.empty())
    lanes = []
    for index, name in enumerate(names):
        player = index % 2
        move = catalogue[name]
        moves = jax.tree.map(lambda bank, item: bank.at[player, 0, 0].set(item), base.team.moves, move)
        team = base.team.replace(moves=moves, current_hp=base.team.current_hp.at[player, 0, 0].set(mon.max_hp // 2))
        event_context = EventContext(source=jnp.int32(player), cause=jnp.int32(Cause.MOVE), move_id=move.identifier[0])
        state = base.replace(team=team, event_context=event_context)
        lanes.append((jax.random.key(7 + index), state, jnp.int32(player), move, jnp.int32(0), jnp.int32(0)))
    return names, lanes


def item_reaction_panel(lanes, stride):
    """Give selected defenders a triggerable item after a Water hit."""
    panel = []
    for index, lane in enumerate(lanes):
        if index % stride == 0:
            key, state, player, move, stat, boost = lane
            holder = 1 - int(player)
            bulb = (index // stride) % 2 == 0
            item = ItemEnum.ABSORB_BULB if bulb else ItemEnum.WEAKNESS_POLICY
            typing = state.team.type_list.at[holder, 0, 0].set(Type.FIRE)
            team = state.team.replace(type_list=typing, base_types=typing,
                                      item=state.team.item.at[holder, 0, 0].set(item))
            move = move.replace(type=jnp.int32([Type.WATER]))
            lane = key, state.replace(team=team), player, move, stat, boost
        panel.append(lane)
    return panel


def secondary_panel(lanes):
    """Exercise eligible and blocked target effects with independent user boosts."""
    panel = []
    for index, (key, state, player, move, stat, boost) in enumerate(lanes):
        holder = 1 - int(player)
        team = state.team
        if index % 4 != 0:
            team = team.replace(ability=team.ability.at[holder, 0, 0].set(AbilityEnum.SHIELD_DUST))
        effects = move.secondaries
        boost_stages = jnp.zeros_like(effects.user_stages).at[2, 0].set(int(index % 3 == 1))
        effects = effects.replace(mode=jnp.int32([SecondaryEffectType.DEFAULT]),
                                  probabilities=jnp.float32([1., 0., 1.]),
                                  status=jnp.int32([Status.BURN, Status.NONE, Status.NONE]),
                                  confusion=jnp.bool_([False, False, True]), user_stages=boost_stages)
        panel.append((key, state.replace(team=team), player, move.replace(secondaries=effects), stat, boost))
    return panel


def workloads(lanes, batch_size, seed, extra_seeds, panels):
    """Reuse one compiled input shape for seed and callback controls."""
    layouts = batch_layouts(batch_size, seed)
    shuffled = layouts["shuffled"]
    for extra in dict.fromkeys(extra_seeds):
        if extra != seed:
            layouts[f"shuffled-{extra}"] = batch_layouts(batch_size, extra)["shuffled"]
    cases = {}
    if "items" in panels:
        cases["items-sparse"] = item_reaction_panel(lanes, stride=10)
        cases["items-dense"] = item_reaction_panel(lanes, stride=1)
    if "secondaries" in panels:
        cases["secondaries-blocked"] = secondary_panel(lanes)
    inputs = list(lanes)
    for name, panel in cases.items():
        offset = len(inputs)
        layouts[name] = [[offset + i for i in ids] for ids in shuffled]
        inputs.extend(panel)
    return layouts, inputs


def damage_route(*leaves, tree):
    """Vectorize the damage route with a flat JIT boundary for custom trees."""
    inputs = jax.tree.unflatten(tree, leaves)
    return tuple(jax.tree.leaves(jax.vmap(do_damaging_move)(*inputs)))


def canonical_outputs(outputs, batch_size):
    """Digest each lane's complete output, converting typed PRNG keys to words."""
    digests = [hashlib.sha256() for _ in range(batch_size)]
    for leaf in outputs:
        if jax.dtypes.issubdtype(leaf.dtype, jax.dtypes.prng_key):
            leaf = jax.random.key_data(leaf)
        array = np.asarray(leaf)
        for index, digest in enumerate(digests):
            digest.update(array[index].tobytes())
    return [digest.hexdigest() for digest in digests]


def time_layouts(compiled, inputs, layouts, passes):
    """Interleave layouts and synchronize once per full batch."""
    timings = {name: [] for name in layouts}
    names = tuple(layouts)
    for trial in range(passes):
        offset = trial % len(names)
        for name in names[offset:] + names[:offset]:
            times = []
            for batch in inputs[name]:
                start = perf_counter()
                jax.block_until_ready(compiled(*batch))
                times.append(perf_counter() - start)
            timings[name].append(times)
    return timings


def main(argv=None):
    """Measure layouts in one executable, with the persistent cache disabled."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--backend", choices=("cpu", "gpu"), default="gpu")
    parser.add_argument("--batch-size", type=int, default=10)
    parser.add_argument("--seed", type=int, default=19, help="Exact-ratio shuffle seed")
    parser.add_argument("--extra-seed", type=int, action="append", default=[], help="Additional shuffled layout")
    parser.add_argument("--panel", choices=("items", "secondaries"), action="append", default=[])
    parser.add_argument("--passes", type=int, default=3)
    parser.add_argument("--rss-limit-mib", type=int, default=7000)
    parser.add_argument("--profile-dir", type=Path, help="Trace a warmed batch from the shuffled layout")
    args = parser.parse_args(argv)
    if min(args.batch_size, args.passes, args.rss_limit_mib) < 1:
        parser.error("batch size, passes and RSS limit must be positive")

    jax.config.update("jax_enable_compilation_cache", False)
    resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
    result = {"batch_size": args.batch_size, "seed": args.seed, "passes": args.passes,
              "rss_limit_mib": args.rss_limit_mib, "jax_version": jax.__version__,
              "persistent_cache_enabled": bool(jax.config.jax_enable_compilation_cache)}
    _report(result, args.output, "starting")
    Thread(target=_watch_rss, args=(args.rss_limit_mib, result, args.output), daemon=True).start()
    device = jax.devices(args.backend)[0]
    result.update(backend=device.platform, device_kind=device.device_kind)
    cpu = jax.devices("cpu")[0]
    with jax.default_device(cpu):
        names, lanes = fixtures(args.batch_size)
        layouts, cases = workloads(lanes, args.batch_size, args.seed, args.extra_seed, args.panel)
        state_fields, state_tree = jax.tree.flatten_with_path((lanes[0][0], lanes[0][1]))
        buffers = {path[1].name: index for index, (path, _) in enumerate(state_fields)
                   if len(path) == 3 and path[-1] == jax.tree_util.GetAttrKey("data")}
        inputs = {}
        for name, batches in layouts.items():
            inputs[name] = [jax.tree.leaves(jax.device_put(stack([cases[i] for i in ids]), device))
                            for ids in batches]
        tree = jax.tree.structure(stack(lanes[:args.batch_size]))
    flat = inputs["even"][0]
    jax.block_until_ready(inputs)
    result["moves"] = names
    result["total_single_hit_moves"] = 9 * args.batch_size
    result["total_other_moves"] = args.batch_size
    _report(result, args.output, "fixture_ready")

    start = perf_counter()
    traced = jax.jit(partial(damage_route, tree=tree)).trace(*flat)
    result["trace_seconds"] = perf_counter() - start
    result["jaxpr"] = graph_counts(traced.jaxpr)
    _report(result, args.output, "traced")
    start = perf_counter()
    lowered = traced.lower()
    result["lower_seconds"] = perf_counter() - start
    result.update(_instrumentation(lowered, None))
    del traced
    jax.clear_caches()
    gc.collect()
    _report(result, args.output, "lowered")
    start = perf_counter()
    compiled = lowered.compile()
    result["backend_compile_seconds"] = perf_counter() - start
    _report(result, args.output, "compiled")

    result["layouts"] = {}
    reference = {}
    for name, batches in layouts.items():
        attempted = []
        successes = []
        item_events = 0
        for ids, batch in zip(batches, inputs[name], strict=True):
            outputs = jax.block_until_ready(compiled(*batch))
            outcomes = np.asarray(outputs[buffers["hit_results"]])[..., 4]
            attempted.append(np.count_nonzero(outcomes != HitOutcome.UNUSED, axis=-1).tolist())
            successes.append(np.count_nonzero(outcomes == HitOutcome.HIT, axis=-1).tolist())
            event_kinds = unpack_data(outputs[buffers["events"]])[..., INT_FIELDS.index("kind")]
            item_events += int(np.count_nonzero(event_kinds == EventKind.ITEM))
            for lane, digest in zip(ids, canonical_outputs(outputs, args.batch_size), strict=True):
                if lane in reference and digest != reference[lane]:
                    raise AssertionError(f"Output differs across layouts for lane {lane}")
                reference[lane] = digest
        lane_order = sorted(i for batch in batches for i in batch)
        result["layouts"][name] = {
            "lane_ids": batches,
            "other_moves_per_batch": [sum(i % len(lanes) >= 9 * args.batch_size for i in ids) for ids in batches],
            "attempted_hits_per_batch": attempted,
            "successful_hits_per_batch": successes,
            "item_events": item_events,
            "output_digest": hashlib.sha256("".join(reference[i] for i in lane_order).encode()).hexdigest(),
        }
    result["output_leaves"] = state_tree.num_leaves
    result["lane_output_digest"] = hashlib.sha256("".join(reference[i] for i in range(len(names))).encode()).hexdigest()
    _report(result, args.output, "parity_checked")
    for name, passes in time_layouts(compiled, inputs, layouts, args.passes).items():
        samples = [duration for batch in passes for duration in batch]
        result["layouts"][name].update(
            calls_per_second=args.batch_size * len(samples) / sum(samples),
            latency_ms=_latency(samples),
            passes_seconds=[sum(batch) for batch in passes],
            per_batch_mean_ms=[sum(batch) * 1000 / len(batch) for batch in zip(*passes, strict=True)],
        )
    _report(result, args.output, "timed")
    if args.profile_dir:
        invoke = partial(compiled, *inputs["shuffled"][0])
        _profile_execution(invoke, args.profile_dir, 4)
        result["profile_dir"] = str(args.profile_dir)
    _report(result, args.output, "complete")


if __name__ == "__main__":
    main()
