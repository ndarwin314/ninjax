"""Compare a merged move-selection and hit-routing stage on saved GPU stages.

The candidate is a benchmark-only composition of the existing scalar stages.
Each process is guarded at 7,000 MiB RSS and disables the persistent cache.
"""
import argparse
from functools import partial
import os
from pathlib import Path
import pickle
import resource
import sys
from threading import Thread
from time import perf_counter
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from tools import benchmark_staged_step as bench
from tools import benchmark_staged_optimizations as optim

jax = bench.jax


def merged_route(data):
    """Resolve move selection and routing without their intermediate boundary."""
    return bench.route_hit(bench.select_move(data))


def selection_input(fixture, *, env):
    """Recover the input tree immediately before move selection."""
    data = bench.validate(fixture, env=env)
    return bench.attempt(bench.setup_action(bench.prepare(data)))


def flat_selection_input(fixture, *, env, output_trees):
    """Capture the input tree while returning only leaves to the shape probe."""
    values, tree = jax.tree.flatten(selection_input(fixture, env=env))
    output_trees.append(tree)
    return tuple(values)


def selection_input_tree(fixture):
    """Recover the selection input tree without rebuilding shape-only objects."""
    trees = []
    trace = partial(flat_selection_input, env=bench.Battle(), output_trees=trees)
    jax.eval_shape(trace, fixture)
    return trees[-1]


def parse_args():
    """Read paths for the original stages and merged executable."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, required=True)
    parser.add_argument("--merged", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--compile", action="store_true")
    parser.add_argument("--profile", action="store_true")
    parser.add_argument("--rounds", type=int, default=3)
    args = parser.parse_args()
    if args.rounds < 1:
        parser.error("Use a positive round count")
    if args.compile and args.profile:
        parser.error("Profile the saved executable in a separate replay")
    return args


def merge_schedule(stages, executable):
    """Replace the two consecutive route stages with their composition."""
    entry, queued, exit_ = stages
    assert [name for name, _ in queued[2:4]] == ["select_move", "route_hit"]
    return entry, (*queued[:2], ("merged_route", executable), *queued[4:]), exit_


def load_snapshot_stages(archive, device, metadata):
    """Load only the entry and queued stages needed for the two snapshots."""
    with (archive / "manifest.pickle").open("rb") as source:
        saved_metadata, groups, _ = pickle.load(source)
    if saved_metadata != metadata:
        raise ValueError("Stage archive requires the original device and configuration")
    loaded = []
    for group in groups[:2]:
        stages = []
        for name in group:
            with (archive / f"{name}.pickle").open("rb") as source:
                package = pickle.load(source)
            executable = bench.serialize_executable.deserialize_and_load(
                *package, backend=device.client, execution_devices=(device,))
            stages.append((name, executable))
        loaded.append(tuple(stages))
    return loaded


def compile_candidate(args, report, values, input_tree, metadata, device):
    """Compile the merged stage and compare both original pass outputs."""
    entry, queued = load_snapshot_stages(args.archive, device, metadata)
    bench._report(report, args.output, "loaded")
    current = optim.invoke_flat(values, entry)
    examples = []
    for pass_number in range(2):
        current = optim.invoke_flat(current, queued[:2])
        expected = jax.block_until_ready(optim.invoke_flat(current, queued[2:4]))
        examples.append((current, bench.to_host(expected)))
        if pass_number == 0:
            current = optim.invoke_flat(expected, queued[4:])
    # Both snapshot computations have finished, so the original executables
    # need not coexist with the merged backend compilation.
    del entry, queued, current, expected
    bench.clean_frontend()
    bench._report(report, args.output, "snapshots_ready")
    output_trees = []
    function = partial(bench.batch_stage, function=merged_route, input_tree=input_tree,
                       output_trees=output_trees, mapping="vmap")
    started = perf_counter()
    lowered = jax.jit(function).lower(*examples[0][0])
    report["lower_seconds"] = perf_counter() - started
    report["stablehlo_bytes"] = len(lowered.as_text().encode())
    bench.clean_frontend()
    bench._report(report, args.output, "lowered")
    started = perf_counter()
    executable = lowered.compile()
    report["backend_seconds"] = perf_counter() - started
    report["peak_rss_mib"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024
    bench._report(report, args.output, "compiled")
    report["matched_stage_leaves"] = [
        bench.check_reference(jax.block_until_ready(executable(*inputs)), expected)
        for inputs, expected in examples
    ]
    with args.merged.open("wb") as target:
        pickle.dump((metadata, bench.serialize_executable.serialize(executable)), target, protocol=5)
    bench._report(report, args.output, "complete")


def replay(args, report, stages, values, tree, carry_tree, metadata, device):
    """Check full-step parity and alternate warmed baseline and merged calls."""
    with args.merged.open("rb") as source:
        saved_metadata, package = pickle.load(source)
    if saved_metadata != metadata:
        raise ValueError("Merged executable requires the original device and configuration")
    executable = bench.serialize_executable.deserialize_and_load(
        *package, backend=device.client, execution_devices=(device,))
    candidate = merge_schedule(stages, executable)
    gate = jax.jit(partial(optim.any_eligible, carry_tree))
    expected = jax.block_until_ready(optim.invoke(values, stages, gate))
    actual = jax.block_until_ready(optim.invoke(values, candidate, gate))
    report["matched_public_leaves"] = bench.check_reference(
        jax.tree.unflatten(tree, actual), bench.to_host(jax.tree.unflatten(tree, expected)))
    bench._report(report, args.output, "parity_checked")
    schedules = {"baseline": stages, "merged": candidate}
    calls = {name: partial(optim.invoke, values, schedule, gate)
             for name, schedule in schedules.items()}
    optim.paired_timing(calls, args.rounds, report, args.output)
    bench._report(report, args.output, "timed")
    if args.profile:
        # profile_cases uses a fixed-six-pass schedule for a name of baseline.
        optim.profile_cases(values, {"early_exit": stages, "merged": candidate},
                            gate, report, args.output)
    report["peak_rss_mib"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024
    bench._report(report, args.output, "complete")


def main():
    """Run a guarded cold compilation or a warmed paired replay."""
    args = parse_args()
    resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
    jax.config.update("jax_enable_compilation_cache", False)
    settings = SimpleNamespace(mapping="vmap", batch_size=4, workload="mixed", target="step")
    report = {"configuration": {key: str(value) if isinstance(value, Path) else value
                                for key, value in vars(args).items()},
              "xla_flags": os.environ.get("XLA_FLAGS", ""),
              "persistent_cache_enabled": bool(jax.config.jax_enable_compilation_cache),
              "rss_limit_mib": 7000, "stage_timeout_seconds": bench.STAGE_TIMEOUT_SECONDS}
    bench._report(report, args.output, "starting")
    Thread(target=bench._watch_rss, args=(7000, report, args.output), daemon=True).start()
    Thread(target=bench.watch_stage_progress, args=(report, args.output), daemon=True).start()
    gpu, cpu = jax.devices("gpu")[0], jax.devices("cpu")[0]
    with jax.default_device(cpu):
        names, fixtures = bench._cases(settings)
        carry_tree = jax.tree.structure((fixtures[0][0], False, True, True))
        input_tree = selection_input_tree(fixtures[0]) if args.compile else None
        values = jax.tree.leaves(jax.device_put(bench.stack(fixtures), gpu))
    report["fixtures"] = names
    bench._report(report, args.output, "fixture_ready")
    bench.clean_frontend()
    with jax.default_device(gpu):
        metadata = bench.archive_metadata(gpu, settings)
        if args.compile:
            compile_candidate(args, report, values, input_tree, metadata, gpu)
        else:
            stages, tree = bench.load_stages(args.archive, device=gpu, options=settings)
            bench._report(report, args.output, "loaded")
            replay(args, report, stages, values, tree, carry_tree, metadata, gpu)


if __name__ == "__main__":
    main()
