"""Measure optimizations of the staged GPU benchmark using local archives."""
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
from tools.staged.staged_route_experiments import lower_route_candidate, route_adapter, route_eligible_mask
from ninjax.battle.types import Phase
from ninjax.enums.abilities import AbilityEnum
from ninjax.enums.pokemon import StatEnum
from ninjax.side.updates import update_active_fields
from ninjax.teams.construction import make_move


jax = bench.jax
jnp = bench.jnp


def arguments():
    """Parse the fixed four-lane experiment and its local artifact paths."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--reference", type=Path)
    parser.add_argument("--write-reference", type=Path)
    parser.add_argument("--route-inputs", type=Path)
    parser.add_argument("--compile-routes", choices=("gated", "gated_compact"))
    parser.add_argument("--status-only", action="store_true", help="Compile only the replacement status stage")
    parser.add_argument("--include-status-active", action="store_true",
                        help="Also time a variant of the fixture with two active status moves")
    parser.add_argument("--route-archive", type=Path)
    parser.add_argument("--compare-route-archive", type=Path, help="Replay a second route variant in the same process")
    parser.add_argument("--pair-route", action="store_true", help="Interleave each route timing with early exit alone")
    parser.add_argument("--early-only", action="store_true")
    parser.add_argument("--control-batch", action="store_true")
    parser.add_argument("--profile", action="store_true", help="Bracket warmed windows for rocprofv3 --selected-regions")
    parser.add_argument("--profile-full-baseline", action="store_true",
                        help="Also capture the six-pass baseline during paired route profiling")
    parser.add_argument("--rounds", type=int, default=3)
    args = parser.parse_args()
    if args.rounds < 1:
        parser.error("Use a positive round count")
    if args.compile_routes and not (args.route_inputs and args.route_archive):
        parser.error("Supply --route-inputs and --route-archive when compiling candidates")
    if args.status_only and not args.compile_routes:
        parser.error("--status-only requires --compile-routes")
    if args.include_status_active and (args.compile_routes or not args.pair_route or not args.route_archive):
        parser.error("The status-active fixture requires a paired route replay")
    if args.compare_route_archive and not args.route_archive:
        parser.error("A second route variant requires --route-archive")
    if args.profile_full_baseline and not (args.profile and args.route_archive and args.pair_route):
        parser.error("Full baseline capture requires a paired route profile")
    return args


def eligible_lanes(tree, *values):
    """Mirror the accepted queued action predicate after a scheduler pass."""
    state, _, _, accepted = jax.tree.unflatten(tree, values)
    return accepted & ((state.cursor < 2) | (state.battle.instruct_request.player >= 0)) & (
        state.battle.winner < 0) & ~jnp.any(state.acting_player_mask, axis=-1)


def any_eligible(tree, *values):
    """Return one device predicate for the host scheduling decision."""
    return jnp.any(eligible_lanes(tree, *values))


def invoke_flat(values, stages, *, annotation=None):
    """Submit a sequence of stage executables with an already flattened carry."""
    for name, execute in stages:
        if annotation:
            with annotation("ninjax.stage." + name):
                values = execute(*values)
        else:
            values = execute(*values)
    return values


def invoke(values, stages, gate=None, *, annotate=None, audit=None):
    """Dispatch the staged step with at most one host termination check."""
    entry, queued, exit_ = stages
    values = invoke_flat(values, entry, annotation=annotate)
    for index in range(6):
        values = invoke_flat(values, queued, annotation=annotate)
        if index == 1 and gate is not None:
            started = perf_counter()
            if annotate:
                with annotate("ninjax.continuation_check"):
                    needs_more = bool(jax.device_get(gate(*values)))
            else:
                needs_more = bool(jax.device_get(gate(*values)))
            if audit is not None:
                audit.append({"needs_more": needs_more, "check_ms": 1000 * (perf_counter() - started)})
            if not needs_more:
                break
    return invoke_flat(values, exit_, annotation=annotate)


def equip_move(episode, player, name):
    """Set a dynamic fixture's active slot-zero move."""
    battle = episode.battle
    slot = battle.active_index[player, 0]
    moves = jax.tree.map(lambda bank, value: bank.at[player, slot, 0].set(value),
                         battle.team.moves, make_move(name))
    return episode.replace(battle=battle.replace(team=battle.team.replace(moves=moves)))


def controls(fixtures):
    """Cover a third-pass dance, a pivot, a rejected action and a terminal lane."""
    first, action = fixtures[0]
    dance = equip_move(equip_move(first, 0, "Dragon Dance"), 1, "Calm Mind")
    dance = dance.replace(battle=update_active_fields(dance.battle, 1, ability=jnp.int32([AbilityEnum.DANCER])))
    pivot = equip_move(first, 0, "Baton Pass")
    rejected = action.at[0].set(jnp.int32(14))
    terminal = first.replace(phase=jnp.int32(Phase.TERMINAL))
    return [(dance, action), (pivot, action), (first, rejected), (terminal, action)]


def status_active_fixtures(fixtures):
    """Replace the first lane's attacks with a status callback on each pass."""
    first, action = fixtures[0]
    first = equip_move(equip_move(first, 0, "Swords Dance"), 1, "Calm Mind")
    return [(first, action), *fixtures[1:]]


def record_reference(result, tree, expected, report, path, *, key):
    """Compare state, observation, events and PRNG at the public output."""
    report[key] = bench.check_reference(jax.tree.unflatten(tree, result), expected)
    bench._report(report, path, key)


def paired_timing(calls, rounds, fixture_report, path, *, report=None):
    """Alternate execution order and keep timings separate from validation."""
    samples = {name: [] for name in calls}
    names = list(calls)
    for round_number in range(rounds):
        order = names if round_number % 2 == 0 else names[::-1]
        for name in order:
            started = perf_counter()
            jax.block_until_ready(calls[name]())
            samples[name].append(perf_counter() - started)
        fixture_report["samples_seconds"] = samples
        bench._report(fixture_report if report is None else report, path, f"timing_round_{round_number + 1}")
    fixture_report["runtime"] = {
        name: {"p50_batch_ms": statistics.median(values) * 1000,
               "decisions_per_second": 4 * len(values) / sum(values)}
        for name, values in samples.items()
    }


def profile_cases(values, schedules, gate, report, path, *, prefix=""):
    """Capture one synchronized ROCtx-marked window per configuration."""
    library = ctypes.CDLL(os.environ["NINJAX_ROCTX_LIBRARY"])
    library.roctxRangePushA.argtypes = [ctypes.c_char_p]
    library.roctxProfilerResume.argtypes = [ctypes.c_uint64]
    library.roctxProfilerPause.argtypes = [ctypes.c_uint64]
    mark = partial(bench.roctx_range, library)
    if library.roctxProfilerResume(0) != 0:
        raise RuntimeError("ROCtx could not resume selected-region capture")
    try:
        for name, stages in schedules.items():
            with mark(f"ninjax.warmed_invocation.{prefix}{name}"):
                result = invoke(values, stages, gate if name != "baseline" else None, annotate=mark)
                with mark("ninjax.result_wait"):
                    jax.block_until_ready(result)
            bench._report(report, path, f"profiled_{name}")
    finally:
        library.roctxProfilerPause(0)


def main():
    """Load compile artifacts and run an end-to-end benchmark or route compile."""
    args = arguments()
    jax.config.update("jax_enable_compilation_cache", False)
    resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
    settings = SimpleNamespace(mapping="vmap", batch_size=4, workload="mixed", target="step")
    report = {"configuration": {key: str(value) if isinstance(value, Path) else value
                               for key, value in vars(args).items()},
              "xla_flags": os.environ.get("XLA_FLAGS", ""),
              "persistent_cache_enabled": bool(jax.config.jax_enable_compilation_cache),
              "rss_limit_mib": 7000, "stage_timeout_seconds": bench.STAGE_TIMEOUT_SECONDS,
              "affinity": sorted(os.sched_getaffinity(0)), "jax_version": jax.__version__}
    bench._report(report, args.output, "starting")
    Thread(target=bench._watch_rss, args=(7000, report, args.output), daemon=True).start()
    Thread(target=bench.watch_stage_progress, args=(report, args.output), daemon=True).start()
    gpu, cpu = jax.devices("gpu")[0], jax.devices("cpu")[0]
    report.update(device_kind=gpu.device_kind, platform_version=gpu.client.platform_version)
    if args.compile_routes:
        compile_routes(args, report, gpu, settings)
        return

    with jax.default_device(cpu):
        names, fixtures = bench._cases(settings)
        values = jax.tree.leaves(jax.device_put(bench.stack(fixtures), gpu))
        carry_tree = jax.tree.structure((fixtures[0][0], False, True, True))
        if args.include_status_active:
            status_values = jax.tree.leaves(jax.device_put(bench.stack(status_active_fixtures(fixtures)), gpu))
    report["fixtures"] = names
    bench._report(report, args.output, "fixture_ready")
    bench.clean_frontend()

    with jax.default_device(gpu):
        if args.route_archive:
            need_base = args.pair_route or args.compare_route_archive or not args.reference
            base = bench.load_stages(args.archive, device=gpu, options=settings)[0] if need_base else None
            stages, tree = load_route_schedule(args.archive, args.route_archive, gpu, settings, base=base)
            schedules = {args.route_archive.name: stages}
            if args.pair_route:
                schedules = {"early_exit": base, **schedules}
            if args.compare_route_archive:
                other, _ = load_route_schedule(args.archive, args.compare_route_archive, gpu, settings, base=base)
                schedules[args.compare_route_archive.name] = other
        else:
            stages, tree = bench.load_stages(args.archive, device=gpu, options=settings)
            base = stages
            schedules = {"early_exit": stages}
            if not args.early_only:
                schedules = {"baseline": stages, **schedules}
        gate = jax.jit(partial(any_eligible, carry_tree))
        bench._report(report, args.output, "loaded")
        if args.reference:
            with args.reference.open("rb") as source:
                expected = pickle.load(source)
        else:
            baseline = jax.block_until_ready(invoke(values, base))
            bench._report(report, args.output, "baseline_warmed")
            expected = bench.to_host(jax.tree.unflatten(tree, baseline))
            if args.write_reference:
                with args.write_reference.open("wb") as output:
                    pickle.dump(expected, output, protocol=5)
        replay_fixture(args, report, report, values, schedules, gate, tree, expected)
        if args.route_archive:
            report["eligible_lanes_by_pass"] = audit_route_masks(values, base or stages, args.route_archive)
        if args.include_status_active:
            reference = jax.block_until_ready(invoke(status_values, base))
            expected = bench.to_host(jax.tree.unflatten(tree, reference))
            masks = audit_route_masks(status_values, base, args.route_archive)
            assert all(row["status"][0] for row in masks), "Both status moves must reach their callback"
            active_report = report["status_active"] = {
                "fixtures": ["status_pair", *names[1:]], "eligible_lanes_by_pass": masks,
            }
            replay_fixture(args, report, active_report, status_values, schedules, gate, tree, expected)
        if args.control_batch:
            check_control_batch(args, report, gpu, cpu, fixtures, stages, tree, gate)

        if args.route_inputs:
            write_route_inputs(args.route_inputs, report, args.output, fixtures, values, stages, gpu, cpu)
        if args.profile:
            if args.include_status_active:
                profile_cases(status_values, schedules, gate, report, args.output, prefix="status_active.")
            if args.profile_full_baseline:
                jax.block_until_ready(invoke(values, base))
                schedules = {"baseline": base, **schedules}
            profile_cases(values, schedules, gate, report, args.output)
    bench._report(report, args.output, "complete")


def replay_fixture(args, report, fixture_report, values, schedules, gate, tree, expected):
    """Warm the compared schedules, check parity and interleave synchronized timings."""
    fixture_report["accepted_decisions_per_batch"] = int(bench.np.sum(expected[-1]))
    if fixture_report["accepted_decisions_per_batch"] != 4:
        raise ValueError("Every throughput fixture must be accepted")
    for name, schedule in schedules.items():
        checks = []
        result = jax.block_until_ready(invoke(
            values, schedule, None if name == "baseline" else gate, audit=checks))
        fixture_report.setdefault("continuation_checks", {})[name] = checks
        fixture_report.setdefault("staged_calls", {})[name] = 24 if checks and not checks[-1]["needs_more"] else 64
        fixture_report[f"parity_{name}"] = bench.check_reference(jax.tree.unflatten(tree, result), expected)
        bench._report(report, args.output, f"parity_{name}")

    calls = {name: partial(invoke, values, schedule, None if name == "baseline" else gate)
             for name, schedule in schedules.items()}
    paired_timing(calls, args.rounds, fixture_report, args.output, report=report)
    bench._report(report, args.output, "timed")


def check_control_batch(args, report, gpu, cpu, fixtures, stages, tree, gate):
    """Verify that the continuation check preserves a real Dancer follow-up."""
    with jax.default_device(cpu):
        fixtures = controls(fixtures)
        values = jax.tree.leaves(jax.device_put(bench.stack(fixtures), gpu))
    baseline = jax.block_until_ready(invoke(values, stages))
    expected = bench.to_host(jax.tree.unflatten(tree, baseline))
    checks = []
    result = jax.block_until_ready(invoke(values, stages, gate, audit=checks))
    state, timestep, _ = jax.tree.unflatten(tree, result)
    assert checks[0]["needs_more"], "The Dancer control must require a third scheduler pass"
    assert int(state.battle.boosts.normal_boosts[0, 1, StatEnum.ATTACK]) == 1
    assert bool(state.acting_player_mask[1, 0]), "Baton Pass must pause for a replacement"
    assert bool(timestep.extras["invalid_action"][2]), "The no-op fixture must reject the action"
    assert int(state.phase[3]) == int(Phase.TERMINAL)
    report["control_continuation_check"] = checks[0]
    report["control_batch"] = ["dancer", "pivot", "rejected", "terminal"]
    record_reference(result, tree, expected, report, args.output, key="parity_control_batch")


def route_prefix(data, *, env):
    """Expose the routing input tree without compiling the whole step."""
    data = bench.validate(data, env=env)
    return bench.route_hit(bench.select_move(bench.attempt(bench.setup_action(bench.prepare(data)))))


def flat_route_prefix(data, *, env, output_trees):
    """Keep the tree from tracing without reconstructing battle objects from shape stubs."""
    values, tree = jax.tree.flatten(route_prefix(data, env=env))
    output_trees.append(tree)
    return tuple(values)


def route_input_tree(fixture):
    """Recover the route stage PyTree definition from a scalar fixture."""
    trees = []
    trace = partial(flat_route_prefix, env=bench.Battle(), output_trees=trees)
    jax.eval_shape(trace, fixture)
    return trees[-1]


def audit_route_masks(values, stages, archive):
    """Identify which branches were live in the measured two-pass workload."""
    with (archive / "manifest.pickle").open("rb") as source:
        tree = pickle.load(source)[2]
    entry, queued, _ = stages
    values = invoke_flat(values, entry)
    masks = []
    for _ in range(2):
        values = invoke_flat(values, queued[:4])
        masks.append({kind: route_eligible_mask(kind, tree, *values).tolist()
                      for kind in ("damage", "status")})
        values = invoke_flat(values, queued[4:])
    jax.block_until_ready(values)
    return masks


def pack_device_leaves(values):
    """Make a portable snapshot of flat arrays and preserve typed keys."""
    return [(bench.to_host(value), jax.dtypes.issubdtype(value.dtype, jax.dtypes.prng_key))
            for value in values]


def unpack_device_leaves(snapshot, device):
    """Restore flat arrays and their PRNG type onto the benchmark device."""
    arrays = jax.device_put(tuple(value for value, _ in snapshot), device)
    return tuple(jax.random.wrap_key_data(value) if is_key else value
                 for value, (_, is_key) in zip(arrays, snapshot, strict=True))


def write_route_inputs(path, report, report_path, fixtures, values, stages, gpu, cpu):
    """Save established shape, cold compilation inputs and untimed gate cases."""
    with jax.default_device(cpu):
        input_tree = route_input_tree(fixtures[0])
        control = jax.tree.leaves(jax.device_put(bench.stack(controls(fixtures)), gpu))
    entry, queued, _ = stages
    assert [name for name, _ in queued[4:6]] == ["damage", "status"]
    cases = {"damage": [], "status": []}
    counts = {}
    for label, start_values, passes in (("mixed", values, 2), ("controls", control, 3)):
        data = invoke_flat(start_values, entry)
        counts[label] = []
        for _ in range(passes):
            data = invoke_flat(data, queued[:4])
            masks = {}
            for kind, execute in queued[4:6]:
                masks[kind] = [bool(x) for x in route_eligible_mask(kind, input_tree, *data).tolist()]
                output = execute(*data)
                eligible = any(masks[kind])
                if all(case["eligible"] != eligible for case in cases[kind]):
                    cases[kind].append({"eligible": eligible, "input": pack_device_leaves(data),
                                        "output": bench.to_host(output)})
                data = output
            counts[label].append(masks)
            data = invoke_flat(data, queued[6:])
    for name, examples in cases.items():
        assert {case["eligible"] for case in examples} == {False, True}, name
    with path.open("wb") as output:
        pickle.dump((input_tree, cases), output, protocol=5)
    report["eligible_route_lanes"] = counts
    bench._report(report, report_path, "route_inputs_saved")


def compile_routes(args, report, device, settings):
    """Cold compile the selected replacement stages and check live and empty cases."""
    out = args.route_archive
    out.mkdir(parents=True)
    with args.route_inputs.open("rb") as source:
        input_tree, cases = pickle.load(source)
    if args.status_only:
        cases = {"status": cases["status"]}
    report["stages"] = {}
    with jax.default_device(device):
        for kind, examples in cases.items():
            values = unpack_device_leaves(examples[0]["input"], device)
            started = perf_counter()
            lowered, adapter, inputs = lower_route_candidate(kind, args.compile_routes, values, input_tree)
            row = {"lower_seconds": perf_counter() - started, "input_leaves": len(inputs),
                   "output_leaves": lowered.out_tree.num_leaves,
                   "stablehlo_bytes": len(lowered.as_text().encode())}
            report["stages"][kind] = row
            bench.clean_frontend()
            bench._report(report, args.output, f"{kind}_lowered")
            started = perf_counter()
            execute = lowered.compile()
            row["backend_seconds"] = perf_counter() - started
            bench._report(report, args.output, f"{kind}_compiled")
            for example in examples:
                values = unpack_device_leaves(example["input"], device)
                output = jax.block_until_ready(adapter(execute, *values))
                key = "matched_eligible_leaves" if example["eligible"] else "matched_empty_leaves"
                row[key] = bench.check_reference(output, example["output"])
                del output, values
            with (out / f"{kind}.pickle").open("wb") as target:
                pickle.dump(bench.serialize_executable.serialize(execute), target, protocol=5)
            del execute, lowered, inputs
            bench.clean_frontend()
    with (out / "manifest.pickle").open("wb") as target:
        manifest = (bench.archive_metadata(device, settings), args.compile_routes, input_tree)
        if args.status_only:
            manifest = (*manifest, tuple(cases))
        pickle.dump(manifest, target, protocol=5)
    bench._report(report, args.output, "complete")


def load_route_schedule(archive, routes, device, settings, *, base=None):
    """Load the base archive with replacement route executables."""
    with (routes / "manifest.pickle").open("rb") as source:
        route_metadata, variant, route_tree, *replacement_names = pickle.load(source)
    replacements = replacement_names[0] if replacement_names else ("damage", "status")
    with (archive / "manifest.pickle").open("rb") as source:
        metadata, names, tree = pickle.load(source)
    if metadata != route_metadata or metadata != bench.archive_metadata(device, settings):
        raise ValueError("Incompatible base or route stage archive")
    stages = []
    for index, group in enumerate(names):
        existing = dict(base[index]) if base is not None else {}
        compiled = []
        for name in group:
            if name not in replacements and name in existing:
                compiled.append((name, existing[name]))
                continue
            directory = routes if name in replacements else archive
            with (directory / f"{name}.pickle").open("rb") as source:
                execute = bench.serialize_executable.deserialize_and_load(
                    *pickle.load(source), backend=device.client, execution_devices=(device,))
            if directory == routes:
                execute = partial(route_adapter(name, variant, route_tree), execute)
            compiled.append((name, execute))
        stages.append(compiled)
    return stages, tree


if __name__ == "__main__":
    main()
