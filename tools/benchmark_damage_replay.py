"""Replay a saved staged damage pass with controlled hit-count metadata."""
import argparse
import ctypes
import os
from pathlib import Path
import resource
import statistics
import sys
from threading import Thread
from time import perf_counter
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from tools import benchmark_staged_step as bench
from tools import benchmark_staged_optimizations as experiments
from tools.staged_route_experiments import route_eligible_mask
from ninjax.enums.moves import HitRule
from ninjax.enums.pokemon import Type
from ninjax.records.hits import HitOutcome
from ninjax.teams.construction import make_move

jax = bench.jax
jnp = bench.jnp
np = bench.np


def replace_hit_move(data, move):
    """Replace only the move in the hit-routing metadata."""
    context, key, state = data
    move_context, route = context
    hit = (move, *route[-1][1:])
    return ((move_context, (*route[:-1], hit)), key, state)


def lane(tree, index):
    """Select one lane from a batched PyTree for parity checks."""
    return jax.tree.map(lambda value: value[index], tree)


def prepare_cases(data, input_tree):
    """Keep the live lane fixed while changing one skipped hit rule."""
    values = jax.tree.leaves(data)
    mask = np.asarray(route_eligible_mask("damage", input_tree, *values))
    route = data[0][1]
    move = route[-1][0]
    identifiers = np.asarray(move.identifier).reshape(-1)
    live = np.flatnonzero(mask)
    inactive = np.flatnonzero((identifiers == 860) & ~mask)
    if len(live) != 1 or len(inactive) != 1 or identifiers[live[0]] != 585:
        raise ValueError(f"Unexpected second-pass fixture: {mask=}, {identifiers=}")
    live, inactive = int(live[0]), int(inactive[0])
    if int(move.hit_rule[inactive, 0]) == HitRule.SINGLE:
        raise ValueError("Population Bomb must retain its multi-hit rule")
    single = move.replace(hit_rule=move.hit_rule.at[inactive, 0].set(HitRule.SINGLE))
    altered = replace_hit_move(data, single)

    # A separate live Double Hit control uses a normal target and enough HP
    # to observe both hits in the same damage-stage snapshot.
    double = make_move("Double Hit")
    control_move = jax.tree.map(lambda bank, value: bank.at[live].set(value), move, double)
    context, key, state = replace_hit_move(data, control_move)
    player = int(route[3][live])
    target = 1 - player
    slot = int(state.active_index[live, target, 0])
    team = state.team
    types = team.type_list.at[live, target, slot].set(jnp.int32([Type.NORMAL, Type.NONE]))
    hp = team.current_hp.at[live, target, slot, 0].set(10000)
    state = state.replace(team=team.replace(type_list=types, base_types=types, current_hp=hp))
    return {"original": data, "inactive_single": altered, "landed_double_hit": (context, key, state)}, live, inactive


def profile_cases(cases, execute):
    """Mark one synchronized execution of each warmed input for rocprofv3."""
    library = ctypes.CDLL(os.environ["NINJAX_ROCTX_LIBRARY"])
    library.roctxRangePushA.argtypes = (ctypes.c_char_p,)
    library.roctxProfilerResume.argtypes = (ctypes.c_uint64,)
    library.roctxProfilerPause.argtypes = (ctypes.c_uint64,)
    if library.roctxProfilerResume(0) != 0:
        raise RuntimeError("ROCtx could not resume profiling")
    try:
        for name, values in cases.items():
            with bench.roctx_range(library, "ninjax.damage_replay." + name):
                jax.block_until_ready(execute(*values))
    finally:
        library.roctxProfilerPause(0)


def main():
    """Reconstruct pass two, verify its outputs, and time matched inputs."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--rounds", type=int, default=5)
    parser.add_argument("--profile", action="store_true")
    args = parser.parse_args()
    if args.rounds < 1:
        parser.error("rounds must be positive")
    jax.config.update("jax_enable_compilation_cache", False)
    resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
    report = {"xla_flags": os.environ.get("XLA_FLAGS", ""), "persistent_cache_enabled": False,
              "rounds": args.rounds, "rss_limit_mib": 7000}
    bench._report(report, args.output, "starting")
    Thread(target=bench._watch_rss, args=(7000, report, args.output), daemon=True).start()
    settings = SimpleNamespace(mapping="vmap", batch_size=4, workload="mixed", target="step")
    cpu, gpu = jax.devices("cpu")[0], jax.devices("gpu")[0]
    with jax.default_device(cpu):
        names, fixtures = bench._cases(settings)
        tree = experiments.route_input_tree(fixtures[0])
        values = jax.tree.leaves(jax.device_put(bench.stack(fixtures), gpu))
    with jax.default_device(gpu):
        stages, _ = bench.load_stages(args.archive, device=gpu, options=settings)
        entry, queued, _ = stages
        if [name for name, _ in queued[4:6]] != ["damage", "status"]:
            raise ValueError("Unexpected queued stage order")
        values = experiments.invoke_flat(values, entry)
        values = experiments.invoke_flat(values, queued)
        values = experiments.invoke_flat(values, queued[:4])
        data = jax.tree.unflatten(tree, values)
        cases, live, inactive = prepare_cases(data, tree)
        flat = {name: tuple(jax.tree.leaves(case)) for name, case in cases.items()}
        execute = queued[4][1]
        outputs = {name: jax.tree.unflatten(tree, jax.block_until_ready(execute(*inputs)))
                   for name, inputs in flat.items()}
        for index in (live, inactive):
            bench.check_reference(lane(outputs["inactive_single"][1:], index),
                                  bench.to_host(lane(outputs["original"][1:], index)))
        bench.check_reference(lane(outputs["original"][1:], inactive),
                              bench.to_host(lane(data[1:], inactive)))
        hits = np.asarray(outputs["landed_double_hit"][2].hit_results.data[live])
        successful = int(np.count_nonzero((hits[:, 4] == HitOutcome.HIT) & (hits[:, 6] > 0)))
        if successful < 2:
            raise AssertionError(f"Double Hit control did not land twice: {hits.tolist()}")
        report.update(fixtures=names, live_lane=live, inactive_population_bomb_lane=inactive,
                      control_successful_hits=successful, control_hits=hits.tolist(),
                      device_kind=gpu.device_kind, parity="live and inactive state and PRNG matched")
        bench._report(report, args.output, "validated")
        samples = {name: [] for name in flat}
        names = list(flat)
        for index in range(args.rounds):
            order = names if index % 2 == 0 else names[::-1]
            for name in order:
                start = perf_counter()
                jax.block_until_ready(execute(*flat[name]))
                samples[name].append(perf_counter() - start)
        report["samples_seconds"] = samples
        report["median_ms"] = {name: 1000 * statistics.median(times) for name, times in samples.items()}
        bench._report(report, args.output, "timed")
        if args.profile:
            profile_cases(flat, execute)
    bench._report(report, args.output, "complete")


if __name__ == "__main__":
    main()
