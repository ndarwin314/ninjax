"""Replay a saved staged damage pass with controlled hit-count metadata."""
import argparse
import ctypes
from functools import partial
import os
from pathlib import Path
import pickle
import resource
import statistics
import sys
from threading import Thread
from time import perf_counter
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from tools import benchmark_staged_step as bench
from tools import benchmark_staged_optimizations as experiments
from tools.staged.staged_route_experiments import route_eligible_mask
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
    double = make_move("Double Hit").replace(base_power=jnp.int32([2]))
    control_move = jax.tree.map(lambda bank, value: bank.at[live].set(value), single, double)
    context, key, state = replace_hit_move(data, control_move)
    player = int(route[3][live])
    target = 1 - player
    slot = int(state.active_index[live, target, 0])
    team = state.team
    normal = jnp.int32([Type.NORMAL, Type.NONE])
    types = team.type_list.at[live, target, slot].set(normal)
    base_types = team.base_types.at[live, target, slot].set(normal)
    max_hp = team.stat_table.stats[live, target, slot, 0]
    hp = team.current_hp.at[live, target, slot, 0].set(max_hp)
    state = state.replace(team=team.replace(type_list=types, base_types=base_types, current_hp=hp))
    return {"original": data, "inactive_single": altered, "landed_double_hit": (context, key, state)}, live, inactive


def profile_cases(calls):
    """Mark one synchronized execution of each warmed input for rocprofv3."""
    library = ctypes.CDLL(os.environ["NINJAX_ROCTX_LIBRARY"])
    library.roctxRangePushA.argtypes = (ctypes.c_char_p,)
    library.roctxProfilerResume.argtypes = (ctypes.c_uint64,)
    library.roctxProfilerPause.argtypes = (ctypes.c_uint64,)
    if library.roctxProfilerResume(0) != 0:
        raise RuntimeError("ROCtx could not resume profiling")
    try:
        for name, (execute, values) in calls.items():
            with bench.roctx_range(library, "ninjax.damage_replay." + name):
                jax.block_until_ready(execute(*values))
    finally:
        library.roctxProfilerPause(0)


def time_cases(calls, rounds, report, output):
    """Alternate synchronized timing order, then record per-case medians."""
    samples = {name: [] for name in calls}
    names = list(calls)
    for index in range(rounds):
        for name in names if index % 2 == 0 else names[::-1]:
            execute, values = calls[name]
            start = perf_counter()
            jax.block_until_ready(execute(*values))
            samples[name].append(perf_counter() - start)
    report["samples_seconds"] = samples
    report["median_ms"] = {name: 1000 * statistics.median(times) for name, times in samples.items()}
    bench._report(report, output, "timed")


def load_damage(package, device):
    """Load one saved executable on the matched device."""
    return bench.serialize_executable.deserialize_and_load(
        *package, backend=device.client, execution_devices=(device,))


def check_cases(execute, inputs, expected):
    """Check every route output leaf on each saved fixture."""
    return {name: bench.check_reference(jax.block_until_ready(execute(*values)), expected[name])
            for name, values in inputs.items()}


def candidate_run(args, report, device, settings):
    """Compile or time the eligible-hit-loop stage using saved replay inputs."""
    with (args.archive / "manifest.pickle").open("rb") as source:
        metadata, _, _ = pickle.load(source)
    if metadata != bench.archive_metadata(device, settings):
        raise ValueError("The damage archive requires its original device and compiler configuration")
    with args.cases.open("rb") as source:
        tree, snapshots = pickle.load(source)
    inputs = {name: experiments.unpack_device_leaves(snapshot, device)
              for name, (snapshot, _) in snapshots.items()}
    expected = {name: output for name, (_, output) in snapshots.items()}
    bench._report(report, args.output, "cases_loaded")
    if args.compile:
        traced = partial(bench.batch_stage, function=bench.damage, input_tree=tree,
                         output_trees=[], mapping="vmap")
        started = perf_counter()
        lowered = jax.jit(traced).lower(*inputs["original"])
        report.update(lower_seconds=perf_counter() - started,
                      stablehlo_bytes=len(lowered.as_text().encode()))
        bench.clean_frontend()
        bench._report(report, args.output, "lowered")
        started = perf_counter()
        execute = lowered.compile()
        report["backend_seconds"] = perf_counter() - started
        bench._report(report, args.output, "compiled")
        report["matched_leaves"] = check_cases(execute, inputs, expected)
        with args.candidate.open("wb") as target:
            pickle.dump((metadata, bench.serialize_executable.serialize(execute)), target, protocol=5)
        return

    with (args.archive / "damage.pickle").open("rb") as source:
        baseline = load_damage(pickle.load(source), device)
    with args.candidate.open("rb") as source:
        candidate_metadata, package = pickle.load(source)
    if candidate_metadata != metadata:
        raise ValueError("The candidate requires the original device and compiler configuration")
    candidate = load_damage(package, device)
    del package
    bench._report(report, args.output, "executables_loaded")
    executables = {"baseline": baseline, "eligible": candidate}
    report["matched_leaves"] = {name: check_cases(execute, inputs, expected)
                                for name, execute in executables.items()}
    bench._report(report, args.output, "validated")
    calls = {f"{case}.{variant}": (execute, values) for case, values in inputs.items()
             for variant, execute in executables.items()}
    time_cases(calls, args.rounds, report, args.output)
    if args.profile:
        profile_cases(calls)


def main():
    """Reconstruct pass two, verify its outputs, and time matched inputs."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--rounds", type=int, default=5)
    parser.add_argument("--profile", action="store_true")
    parser.add_argument("--cases", type=Path, help="Snapshots from a profiled diagnostic replay")
    parser.add_argument("--candidate", type=Path, help="Saved eligibility-guarded stage")
    parser.add_argument("--compile", action="store_true", help="Compile the candidate from saved snapshots")
    args = parser.parse_args()
    if args.rounds < 1:
        parser.error("rounds must be positive")
    if bool(args.cases) != bool(args.candidate) or (args.compile and not args.cases):
        parser.error("Supply --cases and --candidate together to compile or replay a candidate")
    if args.compile and args.profile:
        parser.error("Profile the saved candidate in a separate replay")
    jax.config.update("jax_enable_compilation_cache", False)
    resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
    report = {"configuration": {key: str(value) if isinstance(value, Path) else value
                               for key, value in vars(args).items()},
              "xla_flags": os.environ.get("XLA_FLAGS", ""), "persistent_cache_enabled": False,
              "rounds": args.rounds, "rss_limit_mib": 7000,
              "stage_timeout_seconds": bench.STAGE_TIMEOUT_SECONDS}
    bench._report(report, args.output, "starting")
    Thread(target=bench._watch_rss, args=(7000, report, args.output), daemon=True).start()
    Thread(target=bench.watch_stage_progress, args=(report, args.output), daemon=True).start()
    settings = SimpleNamespace(mapping="vmap", batch_size=4, workload="mixed", target="step")
    cpu, gpu = jax.devices("cpu")[0], jax.devices("gpu")[0]
    report.update(device_kind=gpu.device_kind, platform_version=gpu.client.platform_version,
                  jax_version=jax.__version__)
    if args.cases:
        with jax.default_device(gpu):
            candidate_run(args, report, gpu, settings)
        bench._report(report, args.output, "complete")
        return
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
        if successful != 2:
            raise AssertionError(f"Double Hit control did not land twice: {hits.tolist()}")
        report.update(fixtures=names, live_lane=live, inactive_population_bomb_lane=inactive,
                      control_successful_hits=successful, control_hits=hits.tolist(),
                      device_kind=gpu.device_kind, parity="live and inactive state and PRNG matched")
        bench._report(report, args.output, "validated")
        if args.profile:
            snapshot = args.output.with_suffix(".cases.pickle")
            with snapshot.open("wb") as target:
                pickle.dump((tree, {name: (experiments.pack_device_leaves(values),
                                            bench.to_host(tuple(jax.tree.leaves(outputs[name]))))
                                    for name, values in flat.items()}), target, protocol=5)
            report["cases_snapshot"] = str(snapshot)
        calls = {name: (execute, values) for name, values in flat.items()}
        time_cases(calls, args.rounds, report, args.output)
        if args.profile:
            profile_cases(calls)
    bench._report(report, args.output, "complete")


if __name__ == "__main__":
    main()
