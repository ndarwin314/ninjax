"""Replay two saved width-eight stages under an argument-aware ROCm tool."""
import argparse
import ctypes
import os
from functools import partial
from pathlib import Path
import sys
from threading import Thread
from time import perf_counter

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
if os.environ.get("NINJAX_ROCM_SITE"):
    sys.path.append(os.environ["NINJAX_ROCM_SITE"])

from tools import benchmark_compact_events as experiment
from tools import benchmark_gate_matrix as matrix
from tools import benchmark_move_pipeline as moves
from tools import benchmark_staged_candidates as saved
from tools import benchmark_staged_optimizations as optim
from tools import benchmark_staged_step as bench

jax = bench.jax
DEST = Path(".profiling/graph-update-detail")


def load_inputs(gpu):
    """Load the exact prepared mixed batch and its saved route/damage oracles."""
    snapshots = matrix.RUN / "off-8"
    prepare_tree, prepare = saved.read_pickle(snapshots / "prepare-snapshots.pickle")
    original, prepared = prepare["mixed.1"]
    episode_size = prepare_tree.children()[0].num_leaves
    packed = tuple((value, original[index][1] if index < episode_size else False)
                   for index, value in enumerate(prepared))
    initial = optim.unpack_device_leaves(packed, gpu)
    tree, routes = saved.read_pickle(snapshots / "damage-snapshots.pickle")
    return initial, tree, [routes[label] for label in ("mixed.1", "mixed.2")]


def stages(args, tree, metadata, gpu):
    """Load the same executable archives used for the timed compact schedule."""
    setup = matrix.replacement(args, "setup_idle", metadata, gpu)[1]
    route = saved.wrapped_archive(args.previous / "attempt_route.pickle", gpu, metadata)
    damage = matrix.replacement(args, "damage", metadata, gpu)[1]
    aftermath = (
        ("status", matrix.stage_control(args, "status", gpu, tree)),
        ("finalize_hit", matrix.replacement(args, "forced", metadata, gpu)[1]),
        ("finalize_move", matrix.stage_control(args, "finalize_move", gpu, tree)),
        ("dispatch_other", experiment.load_candidate(experiment.Path(".profiling/compact-events/on-8"),
                                                     "dispatch_other", metadata, gpu)),
        ("retire_action", matrix.stage_control(args, "retire_action", gpu, tree)),
    )
    return setup, route, damage, aftermath


def call(executable, inputs, *, label, mark, report, progress):
    """Synchronize outside the executable and identify its HIP callbacks."""
    mark(label.encode())
    started = perf_counter()
    try:
        output = jax.block_until_ready(executable(*inputs))
    finally:
        mark(b"")
    report["stage_seconds"][label] = perf_counter() - started
    bench._report(report, progress, label)
    return output


def hlo(executable, name):
    """Save the runtime's optimized HLO to map compiled kernel symbols."""
    raw = executable.args[0] if isinstance(executable, partial) else executable
    text = raw.as_text()
    if text:
        (DEST / f"{name}.optimized.hlo").write_text(text)


def main():
    """Warm once, trace both actual queued pass inputs, and verify outputs."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tool", type=Path, required=True)
    parser.add_argument("--rounds", type=int, default=3)
    args = parser.parse_args()
    args.width = args.batch_size = 8
    args.label, args.mapping, args.workload, args.target = "on-8", "vmap", "mixed", "step"
    args.previous = matrix.PREVIOUS / args.label
    args.archive = args.previous / "stages"
    args.output = matrix.RUN / args.label / "combined.json"
    args.saved_off = False

    tool = ctypes.CDLL(str(args.tool.resolve()))
    mark = tool.graph_trace_set_stage
    mark.argtypes = (ctypes.c_char_p,)
    mark.restype = None
    progress = DEST / "replay-progress.json"
    report = {"mode": "on-8", "cache_enabled": False, "stage_seconds": {}, "parity": {}}
    bench._report(report, progress, "starting")
    Thread(target=bench._watch_rss, args=(7000, report, progress), daemon=True).start()
    Thread(target=bench.watch_stage_progress, args=(report, progress), daemon=True).start()
    jax.config.update("jax_enable_compilation_cache", False)
    gpu = jax.devices("gpu")[0]
    metadata = bench.archive_metadata(gpu, args)
    with jax.default_device(gpu):
        initial, tree, references = load_inputs(gpu)
        setup, route, damage, aftermath = stages(args, tree, metadata, gpu)
        for function, name in ((route, "attempt_route"), (damage, "damage")):
            hlo(function, name)
        bench._report(report, progress, "archives_loaded")
        run = partial(call, mark=mark, report=report, progress=progress)
        setup_input = initial
        inputs = []
        for number, (route_reference, damage_reference) in enumerate(references, 1):
            setup_output = run(setup, setup_input, label=f"seed.setup.{number}")
            route_input = setup_output[:-1]
            route_output = run(route, route_input, label=f"cold.attempt_route.{number}")
            report["parity"][f"attempt_route.{number}"] = moves.check_leaves(
                route_output, tuple(value for value, _ in route_reference))
            damage_output = run(damage, route_output, label=f"cold.damage.{number}")
            report["parity"][f"damage.{number}"] = moves.check_leaves(damage_output, damage_reference)
            inputs.append(route_input)
            if number == 1:
                setup_input = damage_output
                for name, execute in aftermath:
                    setup_input = run(execute, setup_input, label=f"seed.{name}.1")
        del aftermath
        for round_index in range(1, args.rounds + 1):
            for number, route_input in enumerate(inputs, 1):
                result = run(route, route_input, label=f"warm.attempt_route.{number}.{round_index}")
                run(damage, result, label=f"warm.damage.{number}.{round_index}")
        bench._report(report, progress, "complete")


if __name__ == "__main__":
    main()
