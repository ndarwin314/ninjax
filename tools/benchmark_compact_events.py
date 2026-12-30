"""Compare compact dispatch and grouped condition events at a chosen batch width."""
import argparse
from functools import partial
import os
from pathlib import Path
import resource
import sys
from threading import Thread
from time import perf_counter

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
if os.environ.get("NINJAX_ROCM_SITE"):
    sys.path.append(os.environ["NINJAX_ROCM_SITE"])

from ninjax.enums.field import Weather, WeatherEnum
from ninjax.records.events import Cause, EventKind
from tools import benchmark_finalizer_fusion as directed
from tools import benchmark_gate_matrix as matrix
from tools import benchmark_move_pipeline as moves
from tools import benchmark_staged_candidates as saved
from tools import benchmark_staged_optimizations as optim
from tools import benchmark_staged_step as bench
from tools.staged import staged_action_gate_candidates as actions
from tools.staged import staged_condition_event_candidate as conditions
from tools.staged import staged_field_gate_candidate as field
from tools.staged import staged_prepare_gate_candidate as prepare
from tools.staged import staged_setup_mask_candidate as setup

jax = bench.jax
EVENT_STAGES = ("prepare", "setup_action", "retire_action", "finish")
TIMED_FIXTURES = ("mixed", "no_moves", "scheduler", "conditions")
CONDITION_ACTIONS = (("Stealth Rock", 0), ("Spikes", 2), ("Reflect", 4), ("Trick Room", 10))
GATES = {"prepare": "prepare", "setup_action": "setup_idle",
         "dispatch_other": "checkpoint", "finish": "field_delayed"}


def arguments():
    """Select the candidate build or matched replay for one buffer mode."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("build", "replay", "oracle"))
    parser.add_argument("--buffers", choices=("off", "on"), required=True)
    parser.add_argument("--width", type=int, default=8, help="Actual vmap batch size")
    parser.add_argument("--rss-limit-mib", type=int, default=7000,
                        help="Host memory guard, or zero to disable")
    parser.add_argument("--stage", choices=("dispatch_other", *EVENT_STAGES))
    parser.add_argument("--variant", nargs="+", choices=("dispatch", "events", "both"), default=["dispatch"])
    parser.add_argument("--rounds", default=7, type=int)
    parser.add_argument("--profile", action="store_true")
    parser.add_argument("--fixtures", nargs="+", choices=(*matrix.FIXTURES, "instruct", "conditions"),
                        default=(*matrix.FIXTURES, "instruct", "conditions"))
    args = parser.parse_args()
    if args.width <= 0 or args.rss_limit_mib < 0:
        parser.error("Width must be positive and RSS limit must be nonnegative")
    if (args.mode == "build") != (args.stage is not None):
        parser.error("build requires --stage")
    args.label = f"{args.buffers}-{args.width}"
    args.batch_size = args.width
    args.workload, args.mapping, args.target = "mixed", "vmap", "step"
    args.previous = matrix.PREVIOUS / args.label
    args.archive = args.previous / "stages"
    args.output = matrix.RUN / args.label / "combined.json"
    args.saved_off = False
    args.candidate, args.queue = matrix.RETAINED, "tail"
    return args


def stage_control(args, stage, gpu, metadata, tree):
    """Load the combined control for an isolated stage comparison."""
    if stage in GATES:
        return matrix.replacement(args, GATES[stage], metadata, gpu)[1]
    return matrix.stage_control(args, stage, gpu, tree)


def snapshot_cases(args, gpu, metadata):
    """Recover flat inputs, including the combined dispatch outputs for retirement."""
    stage = args.stage
    sample_stage = "dispatch_other" if stage == "retire_action" else stage
    sample_args = argparse.Namespace(**(vars(args) | {"mode": "screen"}))
    tree, cases = matrix.samples(sample_args, sample_stage, gpu)
    if stage != "retire_action":
        return tree, {label: inputs for label, (inputs, _) in cases.items()}
    execute = stage_control(args, sample_stage, gpu, metadata, tree)
    metadata_tree, key, battle = tree.children()
    state, prepared, work, replaced, valid, accepted, *_ = metadata_tree.children()
    current, *fields = prepared.children()
    completed = jax.tree_util.treedef_tuple((current, key, battle, *fields))
    output_tree = jax.tree_util.treedef_tuple((state, completed, work, replaced, valid, accepted))
    return output_tree, {label: jax.block_until_ready(execute(*inputs))
                         for label, (inputs, _) in cases.items()}


def lower(stage, values, tree):
    """Lower the candidate at the same boundary and with the same gates."""
    if stage == "dispatch_other":
        return actions.lower_compact_dispatch(values, tree), actions.compact_adapter(tree)
    with conditions.grouped_conditions():
        return lower_event_stage(stage, values, tree)


def lower_event_stage(stage, values, tree):
    """Use the original event-using stages and their saved schedule gates."""
    if stage == "prepare":
        return prepare.lower_candidate("prepare", values, tree)
    if stage == "setup_action":
        return setup.lower_candidate("setup_idle", values, tree)
    if stage == "finish":
        return field.lower_candidate("finish_delayed", values, tree)
    mapped = partial(bench.batch_stage, function=bench.retire_action, input_tree=tree,
                     output_trees=[], mapping="vmap")
    return jax.jit(mapped).lower(*values), setup._execute_flat


def build(args, report, path, metadata, gpu):
    """Cold compile and check every archived case against the combined stage."""
    tree, cases = snapshot_cases(args, gpu, metadata)
    bench._report(report, path, "lowering")
    start = perf_counter()
    lowered, adapter = lower(args.stage, cases["mixed.1"], tree)
    report.update(lower_seconds=perf_counter() - start,
                  hlo_bytes=len(lowered.as_text().encode()),
                  input_leaves=lowered.in_tree.num_leaves,
                  output_leaves=lowered.out_tree.num_leaves)
    bench.clean_frontend()
    bench._report(report, path, "lowered")
    start = perf_counter()
    executable = lowered.compile()
    report["compile_seconds"] = perf_counter() - start
    del lowered
    bench.clean_frontend()
    bench._report(report, path, "compiled")
    control = stage_control(args, args.stage, gpu, metadata, tree)
    for label, inputs in cases.items():
        report["parity"][label] = moves.check_leaves(adapter(executable, *inputs),
                                                   bench.to_host(control(*inputs)))
        bench._report(report, path, f"{label}_parity")
    saved.write_pickle(path.parent / f"{args.stage}.pickle",
                       (metadata, tree, bench.serialize_executable.serialize(executable)))


def load_candidate(directory, stage, metadata, gpu):
    """Load one candidate and restore the original staged output interface."""
    archived, tree, package = saved.read_pickle(directory / f"{stage}.pickle")
    if archived != metadata:
        raise ValueError(f"Incompatible {stage} archive")
    execute = saved.load_package(package, gpu)
    return partial(actions.compact_adapter(tree), execute) if stage == "dispatch_other" else execute


def conditions_cases(args, cpu):
    """Exercise condition events on both actions and on field expiry."""
    with jax.default_device(cpu):
        _, fixtures = bench._cases(args)
        state, action = fixtures[0]
        cases = []
        for name, _ in CONDITION_ACTIONS:
            current = optim.equip_move(optim.equip_move(state, 0, name), 1, "Rain Dance")
            battle = current.battle.replace(gravity_duration=bench.jnp.int32(1),
                                            weather=Weather(WeatherEnum.NONE, 0))
            cases.append((current.replace(battle=battle), bench.jnp.zeros_like(action)))
        return cases


def check_conditions(result, output_tree):
    """Require action condition events and end-of-turn Gravity expiry."""
    episode_tree = output_tree.children()[0]
    episode = episode_tree.unflatten(result[:episode_tree.num_leaves])
    events = bench.to_host(jax.vmap(type(episode.battle.events).unpack)(episode.battle.events))
    field_expiry = (events.valid & (events.kind == EventKind.CONDITION) &
                    (events.detail == 11) & (events.cause == Cause.FIELD) &
                    (events.before == 1) & (events.after == 0))
    expected = bench.np.resize([detail for _, detail in CONDITION_ACTIONS], events.valid.shape[0])
    action_conditions = (events.valid & (events.kind == EventKind.CONDITION) &
                         (events.source == 0) & (events.detail == expected[:, None]))
    weather = (events.valid & (events.kind == EventKind.WEATHER) & (events.source == 1) &
               (events.before == WeatherEnum.NONE) & (events.after == WeatherEnum.RAIN))
    if not (field_expiry.any(axis=1) & action_conditions.any(axis=1) & weather.any(axis=1)).all():
        raise AssertionError("Each directed lane must record both actions and Gravity expiry")
    return action_conditions.sum(axis=1).tolist()


def replay_inputs(args, archive, cpu, gpu):
    """Use the same portable, device-resident inputs for each paired replay."""
    if archive.exists():
        stored, carry_tree, setup_tree = saved.read_pickle(archive)
        for label, values in stored.items():
            if any(value.shape[0] != args.width for value, _ in values):
                raise ValueError(f"Incompatible replay inputs for {label}: expected width {args.width}")
        return {label: optim.unpack_device_leaves(values, gpu)
                for label, values in stored.items()}, carry_tree, setup_tree
    fixture_args = argparse.Namespace(**(vars(args) | {"fixtures": matrix.FIXTURES}))
    batches, carry_tree, setup_tree, _ = matrix.make_fixtures(fixture_args, cpu, gpu)
    batches["instruct"] = directed.instruct_batch(args, cpu, gpu)
    with jax.default_device(cpu):
        cases = conditions_cases(args, cpu)
        batches["conditions"] = jax.device_put(
            bench.repeat_lanes(bench.stack(cases), args.width, len(cases)), gpu)
    values = {label: tuple(jax.tree.leaves(batch)) for label, batch in batches.items()}
    stored = {label: optim.pack_device_leaves(leaves) for label, leaves in values.items()}
    saved.write_pickle(archive, (stored, carry_tree, setup_tree))
    return values, carry_tree, setup_tree


def replay(args, report, path, metadata, gpu, cpu):
    """Load shared stages once and run one paired comparison per variant."""
    inputs = path.parent.parent / ("replay-inputs.pickle" if args.width == 8
                                  else f"replay-inputs-{args.width}.pickle")
    batches, carry_tree, setup_tree = replay_inputs(args, inputs, cpu, gpu)
    bench.clean_frontend()
    bench._report(report, path, "fixtures_ready")
    original, previous, output_tree = matrix.previous_schedules(args, gpu, metadata)
    del original
    bench.clean_frontend()
    control = matrix.combined_schedule(args, previous, metadata, gpu)
    del previous
    stages = EVENT_STAGES if any(name != "dispatch" for name in args.variant) else ()
    if any(name != "events" for name in args.variant):
        stages = (*stages, "dispatch_other")
    replacements = {stage: load_candidate(path.parent, stage, metadata, gpu) for stage in stages}
    continuation = jax.jit(partial(optim.any_eligible, carry_tree))
    bench.clean_frontend()
    bench._report(report, path, "schedules_loaded")
    for variant in args.variant:
        stages = () if variant == "dispatch" else EVENT_STAGES
        if variant != "events":
            stages = (*stages, "dispatch_other")
        candidate = saved.substitute(control, {stage: replacements[stage] for stage in stages})
        report.update(variant=variant, cases={})
        variant_path = path.with_name(f"replay-{variant}.json")
        replay_variant(args, report, variant_path, variant, batches, carry_tree,
                       setup_tree, continuation, control, candidate, output_tree)
        bench._report(report, variant_path, "complete")


def replay_variant(args, report, path, variant, batches, carry_tree, setup_tree,
                   continuation, control, candidate, output_tree):
    """Alternate matched full steps and verify all public outputs first."""
    if "drag" in args.fixtures:
        episode_tree = carry_tree.children()[0]
        drag_episode = episode_tree.unflatten(batches["drag"][:episode_tree.num_leaves])
    warm_args = argparse.Namespace(**(vars(args) | {"output": path}))
    for index, label in enumerate(args.fixtures):
        values = batches[label]
        schedules = {"control": control, variant: candidate}
        calls = {name: matrix.invoke_variant(args, "combined", values, schedule, setup_tree, continuation)
                 for name, schedule in schedules.items()}
        # Keep cold deserialized-executable initialization outside the timed passes.
        first_calls = ({name: matrix.warm_variant(warm_args, report, "combined", values, schedule,
                                                 setup_tree, continuation)
                        for name, schedule in schedules.items()} if index == 0 else calls)
        result = first_calls["control"]()
        expected = bench.to_host(result)
        row = report["cases"][label] = {"accepted": int(expected[-1].sum())}
        if label == "drag":
            matrix.check_drag(args, row, drag_episode, result, output_tree)
        if label == "instruct":
            row["move_ids"] = directed.check_instruct(result, output_tree, args.width)
        if label == "conditions":
            if row["accepted"] != args.width:
                raise AssertionError("Every directed condition action must be accepted")
            row["action_condition_events"] = check_conditions(result, output_tree)
            scalar_expected = saved.read_pickle(path.parent.parent / "conditions-reference.pickle")
            scalar_expected = tuple(leaf[bench.np.arange(args.width) % leaf.shape[0]]
                                    for leaf in scalar_expected)
            row["scalar_reference"] = moves.check_leaves(result, scalar_expected)
        row["parity"] = moves.check_leaves(first_calls[variant](), expected)
        if index == 0:
            bench.clean_frontend()
            for call in calls.values():
                jax.block_until_ready(call())
        bench._report(report, path, f"{label}_parity")
        if label not in TIMED_FIXTURES:
            continue
        optim.paired_timing(calls, args.rounds, row, path, report=report)
        matrix.normalize_throughput(row)
        if args.profile and label in ("mixed", "no_moves", "conditions"):
            moves.profile_calls(calls, f"{label}.{variant}")
        bench._report(report, path, f"{label}_timed")


def main():
    """Build or replay in a fresh cache-disabled process under the RSS guard."""
    args = arguments()
    directory = Path(".profiling/compact-events") / args.label
    directory.mkdir(parents=True, exist_ok=True)
    if args.mode == "oracle":
        path = directory.parent / "conditions-oracle.json"
    else:
        path = directory / (f"build-{args.stage}.json" if args.stage else "replay-progress.json")
    resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
    jax.config.update("jax_enable_compilation_cache", False)
    flags = os.environ.get("XLA_FLAGS", "")
    if ("--xla_gpu_enable_command_buffer=" in flags.split()) != (args.buffers == "off"):
        raise ValueError("The requested command-buffer mode does not match XLA_FLAGS")
    report = {"mode": args.mode, "variant": args.stage or tuple(args.variant), "width": args.width,
              "buffers": args.buffers, "xla_flags": flags, "cache_enabled": False,
              "rss_limit_mib": args.rss_limit_mib, "parity": {}, "cases": {},
              "cpu_affinity": sorted(os.sched_getaffinity(0))}
    bench._report(report, path, "starting")
    if args.rss_limit_mib:
        Thread(target=bench._watch_rss, args=(args.rss_limit_mib, report, path), daemon=True).start()
    Thread(target=bench.watch_stage_progress, args=(report, path), daemon=True).start()
    cpu = jax.devices("cpu")[0]
    if args.mode == "oracle":
        expected = bench.reference(conditions_cases(args, cpu), bench.Battle(), cpu=cpu)
        flat = tuple(bench.np.concatenate((leaf, leaf)) for leaf in jax.tree.leaves(expected))
        saved.write_pickle(directory.parent / "conditions-reference.pickle", flat)
        bench._report(report, path, "complete")
        return
    gpu = jax.devices("gpu")[0]
    metadata = bench.archive_metadata(gpu, args)
    with jax.default_device(gpu):
        if args.mode == "build":
            build(args, report, path, metadata, gpu)
        else:
            replay(args, report, path, metadata, gpu, cpu)
    bench._report(report, path, "complete")


if __name__ == "__main__":
    main()
