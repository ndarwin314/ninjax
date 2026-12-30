"""Compare attempt/routing fusion and a batch-wide move gate in staged steps."""
import argparse
import ctypes
from functools import partial
import os
from pathlib import Path
import resource
import sys
from threading import Thread
from time import perf_counter

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from tools import benchmark_merged_routing as merge
from tools import benchmark_staged_candidates as saved
from tools import benchmark_staged_optimizations as optim
from tools import benchmark_staged_step as bench
from tools.staged import staged_move_gate as move_gate
from tools.staged import staged_move_matrix as matrix

jax = bench.jax
jnp = bench.jnp


def arguments():
    """Select an archive, compilation or replay experiment."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("archive", "compile", "replay"))
    parser.add_argument("--width", type=int, required=True)
    parser.add_argument("--rss-limit-mib", type=int, default=7000)
    parser.add_argument("--archive", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--rounds", type=int, default=7)
    parser.add_argument("--profile", action="store_true")
    parser.add_argument("--profile-fixtures", nargs="+", default=("mixed", "no_moves"))
    parser.add_argument("--saved-off", action="store_true")
    parser.add_argument("--variants", nargs="+", choices=("merge", "gate"), default=("merge", "gate"))
    parser.add_argument("--fixtures", nargs="+", choices=("mixed", "status", "no_moves", "one_move", "scheduler"), default=("mixed", "status", "no_moves", "one_move", "scheduler"))
    args = parser.parse_args()
    if args.rounds < 1:
        parser.error("Use a positive round count")
    args.mapping = "vmap"
    if args.width <= 0 or args.rss_limit_mib < 0:
        parser.error("Width must be positive and RSS limit nonnegative")
    args.batch_size = args.width
    args.workload = "mixed"
    args.target = "step"
    return args


def setup_prefix(fixture, *, env):
    """Run the staged entry stages and first queued setup."""
    return bench.setup_action(bench.prepare(bench.validate(fixture, env=env)))


def attempt_route(data):
    """Keep attempt and move preparation in one routing executable."""
    return merge.merged_route(bench.attempt(data))


def probe_setup(fixture, *, env, output_trees):
    """Capture stage trees without reconstructing models from abstract leaves."""
    setup = setup_prefix(fixture, env=env)
    final = bench.finalize_move(bench.finalize_hit(attempt_route(setup)))
    output_trees.extend((jax.tree.structure(setup), jax.tree.structure(final)))
    return tuple(jax.tree.leaves(setup))


def probe_attempt(*values, setup_tree, output_trees):
    """Capture the selection-stage input tree from flat array inputs."""
    result = jax.vmap(bench.attempt)(jax.tree.unflatten(setup_tree, values))
    leaves, tree = jax.tree.flatten(result)
    output_trees.append(tree)
    return tuple(leaves)


def check_leaves(actual, expected):
    """Require the flattened interface shapes and dtypes as well as values."""
    for index, (value, reference) in enumerate(zip(actual, expected, strict=True)):
        if jax.dtypes.issubdtype(value.dtype, jax.dtypes.prng_key):
            value = jax.random.key_data(value)
        if (value.shape, value.dtype) != (reference.shape, reference.dtype):
            raise ValueError(f"Leaf {index} has a different shape or dtype from the control")
    return bench.check_reference(actual, expected)


def fixture_lanes(source, width, *, switch=None):
    """Cycle a small bank or keep only the first move lane for occupancy tests."""
    if switch is not None:
        bank = bench.stack([source[0], switch])
        indices = jnp.minimum(jnp.arange(width), 1)
        episode, action = jax.tree.map(lambda leaf: leaf[indices], bank)
    else:
        episode, action = bench.repeat_lanes(bench.stack(source), width, len(source))
    # Preserve the original four reference keys and fold in later lane IDs.
    if width > 4:
        keys = jax.vmap(jax.random.fold_in)(
            episode.key[4:], jnp.arange(4, width, dtype=jnp.uint32))
        episode = episode.replace(key=episode.key.at[4:].set(keys))
    return episode, action


def create_fixtures(args, cpu, gpu):
    """Build independently keyed batches with controlled move occupancy."""
    with jax.default_device(cpu):
        _, base = bench._cases(args)
        switch_state, switch_action = base[2]
        both_switch = switch_action.at[1].set(9)
        env = bench.Battle()
        mask = env.legal_action_mask(switch_state)
        if not bool(jnp.all(mask[jnp.arange(2), both_switch])):
            raise ValueError("The empty-move fixture requires two legal switches")
        switch = (switch_state, both_switch)
        single = base[0]
        cases = {"mixed": base, "status": optim.status_active_fixtures(base),
                 "no_moves": [switch, base[3]], "one_move": [single],
                 "scheduler": optim.controls(base)}
        batches = {}
        for label in dict.fromkeys(("mixed", *args.fixtures)):
            source = cases[label]
            episode, action = fixture_lanes(source, args.width, switch=switch if label == "one_move" else None)
            batches[label] = jax.device_put((episode, action), gpu)
        carry_tree = jax.tree.structure((base[0][0], False, True, True))
        trees = []
        jax.eval_shape(partial(probe_setup, env=env, output_trees=trees), base[0])
        setup_tree, final_tree = trees
        if final_tree != setup_tree:
            raise ValueError("Cannot bypass move finalization with a different setup tree")
        return batches, carry_tree, setup_tree


def open_control(args, gpu, metadata):
    """Load the existing graph-off schedule or a width-specific stage archive."""
    if args.saved_off:
        variants = ("compact_damage_secondary", "compact_finalize_hit", "delayed_gate", "switch_recharge_gate")
        replacements = {}
        for variant in variants:
            name, _ = saved.compiler(variant)
            name, execute = saved.device_candidate(variant, gpu, metadata, saved.cases_for(name)[0])
            replacements[name] = execute
        return saved.baseline_schedule(gpu, metadata, replacements=replacements)
    if len(saved.read_pickle(args.archive / "manifest.pickle")) == 5:
        return matrix.load_archive(args.archive, args, gpu)[:2]
    return bench.load_stages(args.archive, device=gpu, options=args)


def routing_examples(args, report, batches, metadata, gpu):
    """Capture both pass inputs and reference outputs, then release the archive."""
    stages, _ = open_control(args, gpu, metadata)
    bench._report(report, args.output, "control_loaded")
    entry, queued, _ = stages
    split = next(i for i, (name, _) in enumerate(queued) if name == "damage")
    merged = queued[2][0] == "merged_route"
    examples = []
    for label in batches:
        current = optim.invoke_flat(jax.tree.leaves(batches[label]), entry)
        for pass_index in range(2):
            ready = optim.invoke_flat(current, queued[:1])
            selected = optim.invoke_flat(ready, queued[1:2])
            expected = jax.block_until_ready(optim.invoke_flat(selected, queued[2:split]))
            examples.append((label, pass_index, ready, selected, bench.to_host(expected)))
            if pass_index == 0:
                current = optim.invoke_flat(expected, queued[split:])
            bench._report(report, args.output, f"{label}_pass_{pass_index + 1}_captured")
    bench._report(report, args.output, "snapshots_ready")
    return merged, examples


def compile_routing(args, report, batches, setup_tree, metadata, gpu):
    """Compile routing variants against exact saved stage outputs on two passes."""
    merged, examples = routing_examples(args, report, batches, metadata, gpu)
    bench.clean_frontend()
    controls = [] if merged else [("merged_route", merge.merged_route, 3)]
    controls.append(("attempt_route", attempt_route, 2))
    for name, function, input_index in controls:
        if name == "merged_route":
            trees = []
            jax.eval_shape(partial(probe_attempt, setup_tree=setup_tree, output_trees=trees), *examples[0][2])
            input_tree = trees[0]
        else:
            input_tree = setup_tree
        snapshots = {}
        for example in examples:
            case, pass_index, _, _, expected = example
            snapshots[f"{case}.pass{pass_index + 1}"] = (example[input_index], expected)
        compile_variant(args, report, name, function, input_tree, snapshots, metadata)
    bench._report(report, args.output, "complete")


def compile_variant(args, report, name, function, input_tree, snapshots, metadata):
    """Lower, compile, check and save one alternative routing executable."""
    inputs, _ = next(iter(snapshots.values()))
    staged = partial(bench.batch_stage, function=function, input_tree=input_tree,
                     output_trees=[], mapping="vmap")
    bench._report(report, args.output, name + "_lowering")
    start = perf_counter()
    lowered = jax.jit(staged).lower(*inputs)
    row = report["stages"][name] = {"lower_seconds": perf_counter() - start,
                                   "stablehlo_bytes": len(lowered.as_text().encode())}
    bench.clean_frontend()
    bench._report(report, args.output, name + "_lowered")
    start = perf_counter()
    executable = lowered.compile()
    row["compile_seconds"] = perf_counter() - start
    row["peak_rss_mib"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024
    bench._report(report, args.output, name + "_compiled")
    row["parity"] = {
        case: check_leaves(executable(*values), expected)
        for case, (values, expected) in snapshots.items()
    }
    saved.write_pickle(args.output.parent / f"{name}.pickle",
                       (metadata, bench.serialize_executable.serialize(executable)))
    del lowered, executable
    bench.clean_frontend()


def compile_archive_candidate(inputs, expected, input_tree, *, args, report, metadata):
    """Compile the fusion with the fresh archive's first-pass routing output."""
    snapshots = {"mixed.pass1": (inputs, bench.to_host(expected))}
    compile_variant(args, report, "attempt_route", attempt_route, input_tree, snapshots, metadata)


def substitutions(args, stages, metadata, gpu):
    """Give both routing variants identical surrounding executables."""
    entry, queued, ending = stages
    split = next(i for i, (name, _) in enumerate(queued) if name == "damage")
    if queued[2][0] != "merged_route":
        route = saved.wrapped_archive(args.output.parent / "merged_route.pickle", gpu, metadata)
        queued = (*queued[:2], ("merged_route", route), *queued[split:])
    control = (entry, queued, ending)
    schedules = {"control": control}
    if "merge" in args.variants:
        fused = saved.wrapped_archive(args.output.parent / "attempt_route.pickle", gpu, metadata)
        schedules["merge"] = (entry, (*queued[:1], ("attempt_route", fused), *queued[3:]), ending)
    if "gate" in args.variants:
        schedules["gate"] = control
    return schedules


def profile_calls(calls, label):
    """Collect native trace markers separately from latency sampling."""
    library = ctypes.CDLL(os.environ["NINJAX_ROCTX_LIBRARY"])
    library.roctxRangePushA.argtypes = [ctypes.c_char_p]
    library.roctxProfilerResume.argtypes = [ctypes.c_uint64]
    library.roctxProfilerPause.argtypes = [ctypes.c_uint64]
    mark = partial(bench.roctx_range, library)
    if library.roctxProfilerResume(0) != 0:
        raise RuntimeError("ROCtx could not resume the native trace")
    try:
        for name, call in calls.items():
            with mark(f"ninjax.warmed_invocation.{label}.{name}"):
                jax.block_until_ready(call(annotate=mark))
    finally:
        library.roctxProfilerPause(0)


def check_routing_passes(values, control, fused):
    """Compare exact routing output on each of the first two queued passes."""
    entry, queued, _ = control
    fused_route = fused[1][1][1]
    current = optim.invoke_flat(values, entry)
    matches = []
    for pass_index in range(2):
        setup = optim.invoke_flat(current, queued[:1])
        expected = optim.invoke_flat(setup, queued[1:3])
        matches.append(check_leaves(fused_route(*setup), bench.to_host(expected)))
        if pass_index == 0:
            current = optim.invoke_flat(expected, queued[3:])
    return matches


def replay(args, report, stages, tree, batches, carry_tree, setup_tree, metadata, gpu):
    """Check every output leaf and time matched staged schedules."""
    schedules = substitutions(args, stages, metadata, gpu)
    continuation = jax.jit(partial(optim.any_eligible, carry_tree))
    for label in args.fixtures:
        values = jax.tree.leaves(batches[label])
        calls = {name: partial(optim.invoke, values, schedule, continuation)
                 for name, schedule in schedules.items() if name != "gate"}
        if "gate" in schedules:
            calls["gate"] = partial(move_gate.invoke, values, schedules["gate"], setup_tree, continuation)
        row = report["cases"][label] = {}
        audit = []
        reference = bench.to_host(calls["control"]())
        if len(reference) != tree.num_leaves:
            raise ValueError("The control output does not match the public output tree")
        if args.width == 8 and not args.xla_command_buffers and label in ("no_moves", "one_move"):
            saved.write_pickle(args.output.parent / f"{label}-oracle.pickle", (
                jax.tree.structure(batches[label]), optim.pack_device_leaves(values), reference))
        row["accepted"] = int(reference[-1].sum())
        bench._report(report, args.output, label + "_control_warmed")
        row["parity"] = {}
        for name, call in calls.items():
            if name == "control":
                continue
            result = call(audit=audit if name == "gate" else None)
            row["parity"][name] = check_leaves(result, reference)
            bench._report(report, args.output, f"{label}_{name}_parity")
        if args.width > 4 and "merge" in schedules:
            row["routing_parity"] = check_routing_passes(values, schedules["control"], schedules["merge"])
        row["gate_audit"] = audit
        bench._report(report, args.output, label + "_parity")
        optim.paired_timing(calls, args.rounds, row, args.output, report=report)
        for timing in row["runtime"].values():
            timing["decisions_per_second"] *= row["accepted"] / 4
        if args.profile and label in args.profile_fixtures:
            profile_calls(calls, label)
        bench._report(report, args.output, label + "_finished")
    bench._report(report, args.output, "complete")


def main():
    """Run a single configuration using a process RSS and phase guard."""
    args = arguments()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.xla_command_buffers = "--xla_gpu_enable_command_buffer=" not in os.environ.get("XLA_FLAGS", "").split()
    resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
    jax.config.update("jax_enable_compilation_cache", False)
    report = {"width": args.width, "mode": args.mode, "xla_flags": os.environ.get("XLA_FLAGS", ""),
              "cache_enabled": bool(jax.config.jax_enable_compilation_cache),
              "stages": {}, "cases": {}, "rss_limit_mib": args.rss_limit_mib,
              "cpu_affinity": sorted(os.sched_getaffinity(0))}
    bench._report(report, args.output, "starting")
    if args.rss_limit_mib:
        Thread(target=bench._watch_rss, args=(args.rss_limit_mib, report, args.output), daemon=True).start()
    Thread(target=bench.watch_stage_progress, args=(report, args.output), daemon=True).start()
    gpu, cpu = jax.devices("gpu")[0], jax.devices("cpu")[0]
    batches, carry_tree, setup_tree = create_fixtures(args, cpu, gpu)
    bench.clean_frontend()
    bench._report(report, args.output, "fixtures_ready")
    with jax.default_device(gpu):
        metadata = bench.archive_metadata(gpu, args)
        if args.mode == "archive":
            routing_snapshot = partial(compile_archive_candidate, args=args, report=report, metadata=metadata)
            matrix.build_archive(args.archive, batches["mixed"], args, report, gpu,
                                 routing_snapshot=routing_snapshot)
        elif args.mode == "compile":
            compile_routing(args, report, batches, setup_tree, metadata, gpu)
        else:
            stages, tree = open_control(args, gpu, metadata)
            bench._report(report, args.output, "control_loaded")
            replay(args, report, stages, tree, batches, carry_tree, setup_tree, metadata, gpu)
    bench._report(report, args.output, "complete")


if __name__ == "__main__":
    main()
