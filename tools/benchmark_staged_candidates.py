"""Measure candidate stages against the established graph-off replay."""
import argparse
from functools import partial
from importlib import import_module
import os
from pathlib import Path
import pickle
import sys
from threading import Thread
from time import perf_counter
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tools import benchmark_staged_step as bench
from tools import benchmark_staged_optimizations as optim
from tools.staged.staged_route_experiments import route_adapter
from ninjax.records.events import EventKind

jax = bench.jax
jnp = bench.jnp
RUN = Path(".profiling/staged-opportunities")
BASE = Path(".profiling/staged-optimizations")
PRIOR = Path(".profiling/staged-followup")
NEXT = Path(".profiling/staged-next")
SPEC = {
    "compact_damage": ("damage", "staged_compact_candidates"),
    "compact_finalize_hit": ("finalize_hit", "staged_compact_candidates"),
    "delayed_gate": ("finish", "staged_rare_gates"),
    "switch_recharge_gate": ("dispatch_other", "staged_rare_gates"),
    "secondary_gate": ("damage", "staged_secondary_candidates"),
    "compact_damage_secondary": ("damage", "staged_secondary_candidates"),
}
FILES = {
    "damage": PRIOR / "damage-eligible.pickle",
    "merged_route": PRIOR / "merged-route.pickle",
    "finish": NEXT / "finish-specialized.pickle",
}


def arguments():
    """Read the desired experiment and its local output."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("capture", "compile", "replay", "probe", "full"))
    parser.add_argument("--variant", choices=tuple(SPEC), action="append", default=[])
    parser.add_argument("--profile", action="store_true")
    parser.add_argument("--combined-only", action="store_true",
                        help="Replay candidates alone using the saved control outputs")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--rounds", type=int, default=7)
    parser.add_argument("--width", type=int, choices=(4, 8), default=4)
    args = parser.parse_args()
    if args.mode in ("compile", "replay") and len(args.variant) != 1:
        parser.error("Supply exactly one candidate for compile or replay")
    if args.mode == "full" and not args.variant:
        parser.error("Supply one or more candidates for full replay")
    if args.combined_only and args.mode != "full":
        parser.error("--combined-only requires full replay")
    if args.rounds < 1:
        parser.error("Rounds must be positive")
    if args.width != 4 and args.mode not in ("compile", "replay"):
        parser.error("Recompile isolated stages to measure a wider vmap")
    return args


def read_pickle(path):
    """Read a locally generated input or executable manifest."""
    with path.open("rb") as source:
        return pickle.load(source)


def write_pickle(path, value):
    """Save a portable stage snapshot or executable."""
    with path.open("wb") as target:
        pickle.dump(value, target, protocol=5)


def load_package(package, device):
    """Deserialize a backend executable onto the benchmark device."""
    return bench.serialize_executable.deserialize_and_load(
        *package, backend=device.client, execution_devices=(device,))


def wrapped_archive(path, device, metadata):
    """Read a serialized candidate with its required benchmark configuration."""
    saved_metadata, package = read_pickle(path)
    if saved_metadata != metadata:
        raise ValueError(f"Incompatible executable archive {path}")
    return load_package(package, device)


def baseline_stage(name, device, metadata):
    """Load only the deployed executable needed for an isolated comparison."""
    if name in FILES:
        return wrapped_archive(FILES[name], device, metadata)
    return load_package(read_pickle(BASE / "off-stages" / f"{name}.pickle"), device)


def baseline_schedule(device, metadata, *, replacements=None):
    """Restore the latest measured full schedule with compact status and finish."""
    original, groups, result_tree = read_pickle(BASE / "off-stages" / "manifest.pickle")
    status_path = NEXT / "status-compact"
    status_metadata, variant, route_tree, names = read_pickle(status_path / "manifest.pickle")
    if original != metadata or status_metadata != metadata or names != ("status",):
        raise ValueError("Incompatible baseline schedule archive")
    replacements = replacements or {}
    stages = []
    for group in groups:
        restored = []
        for name in group:
            if name == "route_hit":
                continue
            if name == "select_move":
                name = "merged_route"
            if name in replacements:
                execute = replacements[name]
            elif name == "status":
                execute = load_package(read_pickle(status_path / "status.pickle"), device)
                execute = partial(route_adapter("status", variant, route_tree), execute)
            else:
                execute = baseline_stage(name, device, metadata)
            restored.append((name, execute))
        stages.append(tuple(restored))
    return tuple(stages), result_tree


def fixture_inputs(cpu, device, settings):
    """Build public inputs and the scheduler carry tree on the configured backends."""
    with jax.default_device(cpu):
        _, fixtures = bench._cases(settings)
        carry_tree = jax.tree.structure((fixtures[0][0], False, True, True))
        inputs = {name: jax.tree.leaves(jax.device_put(bench.stack(values), device))
                  for name, values in (("mixed", fixtures), ("status_active", optim.status_active_fixtures(fixtures)))}
    return inputs, carry_tree


def delayed_controls(values, tree, *, due=True):
    """Create live due hits and a countdown-only delayed effect on exact finish inputs."""
    episode, replaced, valid, accepted = jax.tree.unflatten(tree, values)
    battle = episode.battle
    pending = battle.delayed_attacks
    if due:
        pending = pending.replace(
            turns=pending.turns.at[0, :, 0].set(jnp.int32([1, 1])),
            source_slot=pending.source_slot.at[0, :, 0].set(battle.active_index[0, ::-1, 0]),
            move_id=pending.move_id.at[0, :, 0].set(jnp.int32([248, 353])),
        )
    pending = pending.replace(turns=pending.turns.at[1, 0, 0].set(2),
        source_slot=pending.source_slot.at[1, 0, 0].set(battle.active_index[1, 1, 0]),
        move_id=pending.move_id.at[1, 0, 0].set(248))
    episode = episode.replace(battle=battle.replace(delayed_attacks=pending))
    return tuple(jax.tree.leaves((episode, replaced, valid, accepted)))


def snapshot(inputs, output):
    """Save typed keys and exact host output values for a staged comparison."""
    return optim.pack_device_leaves(inputs), bench.to_host(jax.block_until_ready(output))


def recharge_control(values, tree):
    """Enable recharge in one dispatched lane without changing its checkpoint inputs."""
    metadata, key, battle = jax.tree.unflatten(tree, values)
    player = metadata[1][2][0]
    branch = metadata[-2].at[0].set(2)
    volatile = battle.volatile_status
    continuation = volatile.continuation
    continuation = continuation.replace(recharging=continuation.recharging.at[0, player, 0].set(True))
    battle = battle.replace(volatile_status=volatile.replace(continuation=continuation))
    return tuple(jax.tree.leaves(((*metadata[:-2], branch, metadata[-1]), key, battle)))


def capture(args, report, cpu, device, settings, metadata):
    """Capture the deployed stage operands and outputs on both regular fixtures."""
    inputs, carry_tree = fixture_inputs(cpu, device, settings)
    route_tree, _ = read_pickle(BASE / "route-inputs.pickle")
    context, key, state = route_tree.children()
    dispatch_tree = jax.tree_util.treedef_tuple((context.children()[0].children()[0], key, state))
    trees = {"damage": route_tree, "finalize_hit": route_tree,
             "dispatch_other": dispatch_tree, "finish": carry_tree}
    samples = {name: {} for name in trees}
    bench._report(report, args.output, "fixtures_ready")
    with jax.default_device(device):
        (entry, queued, exit_), _ = baseline_schedule(device, metadata)
        bench._report(report, args.output, "loaded")
        for label, values in inputs.items():
            values = optim.invoke_flat(values, entry)
            for number in (1, 2):
                for name, step in queued:
                    previous = values
                    values = step(*values)
                    if name in samples:
                        samples[name][f"{label}.pass{number}"] = snapshot(previous, values)
                        bench._report(report, args.output, f"{label}_{number}_{name}")
            finish = dict(exit_)["finish"]
            samples["finish"][label] = snapshot(values, finish(*values))
            if label == "mixed":
                delayed = delayed_controls(values, carry_tree)
                samples["finish"]["due_and_countdown"] = snapshot(delayed, finish(*delayed))
            bench._report(report, args.output, f"{label}_finish")
        for name, tree in trees.items():
            write_pickle(RUN / f"{name}-inputs.pickle", (tree, samples[name]))
    report["captured"] = {name: list(rows) for name, rows in samples.items()}


def cases_for(name):
    """Prefer established pass snapshots, with prior damage controls as fallback."""
    path = RUN / f"{name}-inputs.pickle"
    if path.exists():
        tree, cases = read_pickle(path)
        if name == "damage":
            _, old_cases = read_pickle(PRIOR / "damage-replay.cases.pickle")
            cases["landed_double_hit"] = old_cases["landed_double_hit"]
            probe = RUN / "secondary-probe-inputs.pickle"
            if probe.exists():
                cases.update(read_pickle(probe))
        return tree, cases
    if name == "damage":
        return read_pickle(PRIOR / "damage-replay.cases.pickle")
    raise FileNotFoundError(path)


def cases_on_device(name, device):
    """Restore input leaves while retaining baseline outputs on the host."""
    tree, snapshots = cases_for(name)
    cases = {label: (optim.unpack_device_leaves(values, device), expected)
             for label, (values, expected) in snapshots.items()}
    return tree, cases


def repeat_example(example, repetitions):
    """Repeat the same four lanes at a wider actual vmap shape."""
    values, expected = example
    wide = tuple(jnp.concatenate([value] * repetitions, axis=0) for value in values)
    golden = tuple(bench.np.concatenate([value] * repetitions, axis=0) for value in expected)
    return wide, golden


def candidate_path(variant, width):
    """Keep independently compiled native widths in different archives."""
    suffix = "" if width == 4 else f"-width{width}"
    return RUN / f"{variant}{suffix}.pickle"


def compiler(variant):
    """Get the owning candidate module without importing unrelated experiments."""
    name, module = SPEC[variant]
    return name, import_module("tools.staged." + module)


def adapter_name(variant):
    """Use the variant name only when a module has multiple versions of a stage."""
    name, module = SPEC[variant]
    return variant if module == "staged_secondary_candidates" else name


def compile_stage(variant, args, report, device, metadata):
    """Compile one candidate in a fresh process and check all captured inputs."""
    name, module = compiler(variant)
    tree, cases = cases_on_device(name, device)
    if args.width != 4:
        label = "mixed" if name == "finish" else "mixed.pass2"
        cases = {label: repeat_example(cases[label], args.width // 4)}
    values, _ = next(iter(cases.values()))
    bench._report(report, args.output, "inputs_loaded")
    started = perf_counter()
    lowered, adapter = module.lower_candidate(adapter_name(variant), values, tree)
    report.update(lower_seconds=perf_counter() - started, stablehlo_bytes=len(lowered.as_text().encode()),
                  input_leaves=lowered.in_tree.num_leaves, output_leaves=lowered.out_tree.num_leaves)
    bench.clean_frontend()
    bench._report(report, args.output, "lowered")
    started = perf_counter()
    execute = lowered.compile()
    report["backend_seconds"] = perf_counter() - started
    bench._report(report, args.output, "compiled")
    report["matched_stage_leaves"] = {
        label: bench.check_reference(jax.block_until_ready(adapter(execute, *values)), expected)
        for label, (values, expected) in cases.items()
    }
    write_pickle(candidate_path(variant, args.width), (metadata, bench.serialize_executable.serialize(execute)))


def device_candidate(variant, device, metadata, tree, *, width=4):
    """Restore an executable with the adapter for its original stage ABI."""
    name, module = compiler(variant)
    execute = wrapped_archive(candidate_path(variant, width), device, metadata)
    return name, partial(module.candidate_adapter(adapter_name(variant), tree), execute)


def replay_stage(variant, args, report, device, metadata):
    """Alternate baseline and candidate timings for identical stage operands."""
    name, _ = compiler(variant)
    tree, cases = cases_on_device(name, device)
    original = baseline_stage(name, device, metadata)
    if name == "dispatch_other":
        values = recharge_control(cases["mixed.pass2"][0], tree)
        cases["recharge"] = values, bench.to_host(jax.block_until_ready(original(*values)))
    if name == "finish":
        values = delayed_controls(cases["mixed"][0], tree, due=False)
        cases["countdown_only"] = values, bench.to_host(jax.block_until_ready(original(*values)))
        verify_delayed_controls(tree, cases, original, report)
    _, updated = device_candidate(variant, device, metadata, tree)
    schedules = {label: ((), (), ((name, step),))
                 for label, step in (("baseline_stage", original), ("candidate", updated))}
    if variant == "compact_damage_secondary":
        _, compact = device_candidate("compact_damage", device, metadata, tree)
        schedules["compaction_only"] = (), (), ((name, compact),)
        cases = {label: cases[label] for label in ("mixed.pass2", "secondary_guaranteed", "live_three")}
    bench._report(report, args.output, "loaded")
    for label, (values, expected) in cases.items():
        row = report.setdefault("cases", {})[label] = {}
        calls = {variant: partial(optim.invoke, values, stage) for variant, stage in schedules.items()}
        row["matched_leaves"] = {
            variant: bench.check_reference(jax.block_until_ready(call()), expected)
            for variant, call in calls.items()
        }
        bench._report(report, args.output, label + "_parity")
        optim.paired_timing(calls, args.rounds, row, args.output, report=report)
        if args.profile:
            optim.profile_cases(values, schedules, None, report, args.output, prefix=label + ".")


def verify_delayed_controls(tree, cases, original, report):
    """Require real delayed-impact events and timer updates in the baseline controls."""
    output_tree = jax.tree_util.treedef_tuple((tree.children()[0], *tree.children()[2:]))
    episode, _, _ = jax.tree.unflatten(output_tree, original(*cases["due_and_countdown"][0]))
    events = episode.battle.events
    resolved = events.valid[0] & (events.kind[0] == EventKind.CONDITION) & (
        (events.detail[0] == 248) | (events.detail[0] == 353)) & (events.before[0] == 1) & (events.after[0] == 0)
    if not bool(jnp.any(resolved)):
        raise AssertionError("The simultaneous-due control must resolve at least one delayed hit")
    ticking, _, _ = jax.tree.unflatten(output_tree, original(*cases["countdown_only"][0]))
    pending = ticking.battle.delayed_attacks
    if int(pending.turns[1, 0, 0]) != 1 or int(pending.move_id[1, 0, 0]) != 248:
        raise AssertionError("Countdown-only control must retain the pending hit after ticking")
    report["delayed_control"] = {"impacts_observed": int(jnp.sum(resolved)),
                                 "countdown_retained": int(pending.turns[1, 0, 0])}


def replay_width(variant, args, report, device, settings, metadata):
    """Compare the same stage implementation at real widths four and eight."""
    name, _ = compiler(variant)
    tree, cases = cases_on_device(name, device)
    label = "mixed" if name == "finish" else "mixed.pass2"
    original = cases[label]
    wide = repeat_example(original, args.width // 4)
    settings4 = SimpleNamespace(**{**vars(settings), "batch_size": 4})
    metadata4 = bench.archive_metadata(device, settings4)
    _, narrow_step = device_candidate(variant, device, metadata4, tree)
    _, wide_step = device_candidate(variant, device, metadata, tree, width=args.width)
    schedules = {"width4": ((), (), ((name, narrow_step),)),
                 f"width{args.width}": ((), (), ((name, wide_step),))}
    fixtures = {"width4": original, f"width{args.width}": wide}
    calls = {key: partial(optim.invoke, fixtures[key][0], stage) for key, stage in schedules.items()}
    report["matched_leaves"] = {
        key: bench.check_reference(jax.block_until_ready(call()), fixtures[key][1]) for key, call in calls.items()
    }
    bench._report(report, args.output, "width_parity")
    optim.paired_timing(calls, args.rounds, report, args.output)
    report["runtime"][f"width{args.width}"]["decisions_per_second"] *= args.width / 4
    if args.profile:
        for key, stage in schedules.items():
            optim.profile_cases(fixtures[key][0], {key: stage}, None, report, args.output)


def probe_secondary(args, report, device, metadata):
    """Compare inactive-lane metadata while keeping the deployed executable fixed."""
    module = import_module("tools.staged.staged_secondary_candidates")
    tree, snapshots = read_pickle(PRIOR / "damage-replay.cases.pickle")
    packed, prior_output = snapshots["original"]
    values = optim.unpack_device_leaves(packed, device)
    data = jax.tree.unflatten(tree, values)
    cases, live, inactive = module.prepare_probe(data, tree)
    live_control = module.prepare_live_three_secondary_control(data, live, inactive)
    cases["live_three"] = tuple(jax.tree.leaves(live_control))
    original = baseline_stage("damage", device, metadata)
    outputs = {label: jax.block_until_ready(original(*values)) for label, values in cases.items()}
    report.update(module.verify_probe_outputs(outputs, tree, live, inactive))
    report["live_control"] = module.verify_live_three_secondary_control(
        live_control, outputs["live_three"], tree, live)
    report["original_matched_leaves"] = bench.check_reference(original(*values), prior_output)
    write_pickle(RUN / "secondary-probe-inputs.pickle", {
        label: snapshot(values, outputs[label]) for label, values in cases.items()
    })
    bench._report(report, args.output, "probe_parity")
    calls = {label: partial(original, *values) for label, values in cases.items()}
    optim.paired_timing(calls, args.rounds, report, args.output)
    if args.profile:
        schedule = {"probe": ((), (), (("damage", original),))}
        for label, values in cases.items():
            optim.profile_cases(values, schedule, None, report, args.output, prefix=label + ".")


def substitute(schedule, candidates):
    """Replace only the precompiled executables selected for one experiment."""
    return tuple(tuple((name, candidates.get(name, execute)) for name, execute in group)
                 for group in schedule)


def invoke_tiles(values, schedule, gate, tile_count):
    """Run one or more independent four-lane tiles to measure serial scaling."""
    return tuple(optim.invoke(values, schedule, gate) for _ in range(tile_count))


def replay_full(args, report, cpu, device, settings, metadata):
    """Measure the selected candidates together through the full step."""
    inputs, carry_tree = fixture_inputs(cpu, device, settings)
    bench._report(report, args.output, "fixtures_ready")
    with jax.default_device(device):
        gate = jax.jit(partial(optim.any_eligible, carry_tree))
        reference = RUN / "full-control-reference.pickle"
        if args.combined_only:
            expected = read_pickle(reference)
        else:
            control, output_tree = baseline_schedule(device, metadata)
            bench._report(report, args.output, "control_loaded")
            expected = {}
            for label, values in inputs.items():
                call = partial(optim.invoke, values, control, gate)
                expected[label] = bench.to_host(jax.tree.unflatten(output_tree, jax.block_until_ready(call())))
                bench._report(report, args.output, label + "_control_warmed")
                sample = report.setdefault("control_only", {})[label] = {}
                optim.paired_timing({"control": call}, args.rounds, sample, args.output, report=report)
            write_pickle(reference, expected)
        replacements = {}
        individual = {}
        for variant in args.variant:
            name, _ = compiler(variant)
            if name in replacements:
                raise ValueError(f"More than one candidate would replace {name}")
            replacements[name] = device_candidate(variant, device, metadata, cases_for(name)[0])[1]
            if not args.combined_only:
                individual[variant] = substitute(control, {name: replacements[name]})
            bench._report(report, args.output, variant + "_loaded")
        if args.combined_only:
            combined, output_tree = baseline_schedule(device, metadata, replacements=replacements)
            stages = {"combined": combined}
        else:
            stages = {"control": control, "combined": substitute(control, replacements)}
        compared = {**stages, **individual} if len(individual) > 1 else stages
        for label, values in inputs.items():
            row = report.setdefault("cases", {})[label] = {}
            calls = {variant: partial(optim.invoke, values, schedule, gate)
                     for variant, schedule in compared.items()}
            row["matched_leaves"] = {
                variant: bench.check_reference(
                    jax.tree.unflatten(output_tree, jax.block_until_ready(call())), expected[label])
                for variant, call in calls.items() if variant != "control"
            }
            bench._report(report, args.output, label + "_parity")
            optim.paired_timing(calls, args.rounds, row, args.output, report=report)
        for count in (2, 4):
            row = report.setdefault("tiles", {})[str(4 * count)] = {}
            calls = {variant: partial(invoke_tiles, inputs["mixed"], schedule, gate, count)
                     for variant, schedule in stages.items()}
            optim.paired_timing(calls, 3, row, args.output, report=report)
            for timing in row["runtime"].values():
                timing["decisions_per_second"] *= count
        if args.profile:
            for label, values in inputs.items():
                optim.profile_cases(values, stages, gate, report, args.output, prefix=label + ".")


def main():
    """Run one guarded capture, compilation or benchmark process."""
    args = arguments()
    RUN.mkdir(parents=True, exist_ok=True)
    bench.STAGE_TIMEOUT_SECONDS = 900
    jax.config.update("jax_enable_compilation_cache", False)
    settings = SimpleNamespace(mapping="vmap", batch_size=args.width, workload="mixed", target="step")
    report = {"mode": args.mode, "variants": args.variant, "persistent_cache_enabled": False,
              "xla_flags": os.environ.get("XLA_FLAGS", ""), "rss_limit_mib": 7000,
              "stage_timeout_seconds": bench.STAGE_TIMEOUT_SECONDS, "width": args.width}
    bench._report(report, args.output, "starting")
    Thread(target=bench._watch_rss, args=(7000, report, args.output), daemon=True).start()
    Thread(target=bench.watch_stage_progress, args=(report, args.output), daemon=True).start()
    cpu, device = jax.devices("cpu")[0], jax.devices("gpu")[0]
    metadata = bench.archive_metadata(device, settings)
    if args.mode == "capture":
        capture(args, report, cpu, device, settings, metadata)
    elif args.mode == "full":
        replay_full(args, report, cpu, device, settings, metadata)
    else:
        with jax.default_device(device):
            if args.mode == "compile":
                compile_stage(args.variant[0], args, report, device, metadata)
            elif args.mode == "replay":
                if args.width == 4:
                    replay_stage(args.variant[0], args, report, device, metadata)
                else:
                    replay_width(args.variant[0], args, report, device, settings, metadata)
            elif args.mode == "probe":
                probe_secondary(args, report, device, metadata)
    bench._report(report, args.output, "complete")


if __name__ == "__main__":
    main()
