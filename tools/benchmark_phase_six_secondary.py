"""Screen staged secondary effects on deterministic matched inputs.

This measures the nested secondary boundary on synthetic inputs or captured
first hits from the continuous rollout.
"""
import argparse
from functools import partial
import json
import os
from pathlib import Path
import pickle
import resource
from time import perf_counter

import jax
import jax.numpy as jnp
import numpy as np

from ninjax.tree import stack
from tools.benchmark_damage_mix import fixtures, secondary_panel
from tools.benchmark_staged_optimizations import unpack_device_leaves
from tools.phase_six_secondary import secondary_candidate, secondary_diagnostics
from tools.phase_six_runner import Compiler, compare_outputs


def make_inputs(width, triggers):
    """Create deterministic synthetic secondary inputs for both players."""
    _, lanes = fixtures(1)
    batch = stack(secondary_panel(lanes))
    selection = jnp.arange(width) % len(lanes)
    keys, states, players, moves, _, _ = jax.tree.map(lambda x: x[selection], batch)
    # Include Sparkling Aria's exceptional callback beside the common lanes.
    exceptional = (jnp.arange(width) % 8 == 0)[:, None]
    moves = moves.replace(identifier=jnp.where(exceptional, 664, moves.identifier))
    if triggers is not None:
        probabilities = jnp.broadcast_to(jnp.arange(3) < triggers, (width, 3)).astype(jnp.float32)
        moves = moves.replace(secondaries=moves.secondaries.replace(probabilities=probabilities))
    reached = jnp.ones((width,), dtype=jnp.bool_)
    raised = jnp.zeros((width,), dtype=jnp.bool_)
    return keys, states, players, moves, reached, raised


def with_active(inputs, active):
    """Zero the secondary roll probability outside the selected prefix."""
    if active is None:
        return inputs
    keys, states, players, moves, reached, raised = inputs
    secondaries = moves.secondaries
    probabilities = jnp.where(jnp.arange(len(keys))[:, None] < active, secondaries.probabilities, 0.)
    return (keys, states, players, moves.replace(secondaries=secondaries.replace(probabilities=probabilities)),
            reached, raised)


def verify_unpadded(inputs, result, valid, reference, size):
    """Check every live lane in full chunks, overlapping the last chunk if needed."""
    for start in range(0, valid, size):
        end = min(start + size, valid)
        part = slice(end - size, end)
        expected = reference(*jax.tree.map(lambda x: x[part], inputs))
        differences = compare_outputs(expected, jax.tree.map(lambda x: x[part], result))
        if differences:
            raise ValueError(f"Padded S0 differs at lanes {part}: {differences}")


def timed_layout(inputs, executables, samples, active, valid_lanes=None, reference=None):
    """Verify and time one layout, interleaving all warmed executables."""
    valid_lanes = len(inputs[0]) if valid_lanes is None else valid_lanes
    inputs = jax.block_until_ready(with_active(inputs, valid_lanes if active is None else min(active, valid_lanes)))
    diagnostics = jax.device_get(secondary_diagnostics(*inputs))
    expected = None
    rows = {}
    for name, execute in executables.items():
        start = perf_counter()
        result = jax.block_until_ready(execute(*inputs))
        elapsed = perf_counter() - start
        if expected is None:
            expected = result
            if reference:
                verify_unpadded(inputs, result, valid_lanes, *reference)
        rows[name] = {"warmup_seconds": elapsed, "differing_output_leaves": compare_outputs(jax.tree.map(lambda x: x[:valid_lanes], expected),
                                                                  jax.tree.map(lambda x: x[:valid_lanes], result)),
                      "sample_seconds": []}
    for index in range(samples):
        names = list(executables)
        for name in names if index % 2 == 0 else names[::-1]:
            start = perf_counter()
            jax.block_until_ready(executables[name](*inputs))
            rows[name]["sample_seconds"].append(perf_counter() - start)
    for row in rows.values():
        times = row["sample_seconds"]
        row.update(median_seconds=float(np.median(times)), p95_seconds=float(np.percentile(times, 95)))
    return {"active_lanes": active, "candidates": rows,
            "slot_count_distribution": np.bincount(diagnostics["slot_count"][:valid_lanes], minlength=4).tolist(),
            "eligible_counts": [int(np.sum(diagnostics["slot_count"][:valid_lanes] > i)) for i in range(3)],
            "target_allowed_count": int(np.sum(diagnostics["target_allowed"][:valid_lanes]))}


def load_snapshot(snapshot, width):
    """Pad captured operands to a stable width and return their valid prefix."""
    with snapshot.open("rb") as source:
        tree, leaves, positions = pickle.load(source)
    inputs = tree.unflatten(unpack_device_leaves(leaves, jax.devices()[0]))
    count = len(positions)
    if not 0 < count <= width:
        raise ValueError(f"Snapshot {snapshot} contains {count} lanes, exceeding width {width}")
    indices = jnp.minimum(jnp.arange(width), count - 1)
    return jax.tree.map(lambda value: value[indices], inputs), count


def run(width, capacities, samples, triggers, active_counts, snapshot=None, snapshots=None):
    """Compile once and replay a panel of padded snapshots at one width."""
    setup_start = perf_counter()
    paths = list(snapshots or [])
    if snapshot:
        paths.insert(0, snapshot)
    if any(n is not None and not 0 <= n <= width for n in active_counts):
        raise ValueError("Active lane counts must fit the execution width")
    first, count = load_snapshot(paths[0], width) if paths else (make_inputs(width, triggers), width)
    setup_seconds = perf_counter() - setup_start
    compiler = Compiler()
    cases = [("S0", "S0", 1), *((f"{strategy}-{size}", strategy, size)
             for strategy in ("S1", "S2", "S3") for size in dict.fromkeys(capacities))]
    try:
        executables = {name: compiler(name, partial(secondary_candidate, strategy=strategy, capacity=size),
                                     *first) for name, strategy, size in cases}
        workloads, references = [], {}
        for index, path in enumerate(paths or [None]):
            inputs, valid = (first, count) if index == 0 else load_snapshot(path, width)
            size = min(valid, 512)
            if path and valid < width and size not in references:
                sample = jax.tree.map(lambda x: x[:size], inputs)
                references[size] = compiler(f"S0-reference-{size}", partial(
                    secondary_candidate, strategy="S0", capacity=1), *sample), size
            reference = references[size] if path and valid < width else None
            layouts = [timed_layout(inputs, executables, samples, active, valid, reference)
                       for active in active_counts]
            workloads.append({"workload": str(path) if path else "synthetic secondary fixture panel",
                              "valid_lanes": valid, "unpadded_check_width": size if reference else None,
                              "layouts": layouts})
            del inputs
    finally:
        compiler.close()
    return {"workload": workloads[0]["workload"], "width": width, "workloads": workloads,
            "layouts": workloads[0]["layouts"], "compact_capacities": capacities,
            "forced_trigger_count": triggers, "setup_seconds": setup_seconds,
            "jax_version": jax.__version__, "devices": [str(d) for d in jax.devices()],
            "persistent_cache_enabled": bool(jax.config.jax_enable_compilation_cache),
            "compilation_cache_dir": jax.config.jax_compilation_cache_dir,
            "xla_flags": os.environ.get("XLA_FLAGS"), "compile": compiler.report,
            "cache_events": dict(compiler.events)}


def main():
    """Run the synthetic screen and save its measurements as JSON."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--width", type=int)
    parser.add_argument("--capacity", type=int, nargs="+", default=[256, 1024, 4096])
    parser.add_argument("--samples", type=int, default=5)
    parser.add_argument("--triggers", type=int, choices=range(4),
                        help="force zero to three independent successful slots per lane")
    parser.add_argument("--active-lanes", type=int, nargs="+", default=[None],
                        help="screen multiple numbers of lanes with nonzero roll probability")
    parser.add_argument("--snapshot", type=Path, action="append", help="trusted first-hit snapshot from Phase 6A diagnostics")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.width is None:
        args.width = 4096 if args.snapshot else 10
    if min(args.width, *args.capacity, args.samples) < 1:
        parser.error("width, capacity and samples must be positive")
    if args.snapshot and args.triggers is not None:
        parser.error("A captured snapshot retains its recorded probabilities")
    start = perf_counter()
    report = run(args.width, args.capacity, args.samples, args.triggers, args.active_lanes, snapshots=args.snapshot)
    report["total_wall_seconds"] = perf_counter() - start
    report["peak_host_rss_mib"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024
    memory = jax.devices()[0].memory_stats()
    report["cumulative_allocator_peak_bytes"] = memory.get("peak_bytes_in_use") if memory else None
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n")
    if any(row["differing_output_leaves"] for workload in report["workloads"] for layout in workload["layouts"] for row in layout["candidates"].values()):
        raise SystemExit("Secondary output parity failed; see the report")


if __name__ == "__main__":
    main()
