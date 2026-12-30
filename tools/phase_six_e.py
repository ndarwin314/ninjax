"""Plan Phase 6E or launch one long-lived GPU worker per distinct static width."""
import argparse
from dataclasses import asdict, dataclass
import json
import os
from pathlib import Path
import subprocess
import sys
from time import perf_counter
from types import SimpleNamespace

import numpy as np

from tools.phase_six_a import GAMES, save_json, settings


EXTENDED = 180_224
WINDOW = 40
DECISIONS = 5_742_940
PHASES = ("all", "6E.1", "6E.2", "6E.3")


@dataclass(frozen=True)
class Case:
    """One schedule, with independent game partitions sharing executable objects."""

    name: str
    width: int = 65_536
    workers: int = 1
    chunk: int = 256
    async_pool: bool = False
    trace: bool = False


def cases(phase):
    """Share E0/F0 across phases and bracket the default-width tests with a repeat."""
    result = [Case("E0", trace=True)]
    if phase in ("all", "6E.2"):
        result.extend([Case("E1", chunk=512, trace=True), Case("E2", chunk=1024, trace=True),
                       Case("E3", chunk=2048, trace=True), Case("E4", chunk=1024, async_pool=True, trace=True)])
    if phase in ("all", "6E.3"):
        result.append(Case("F3", workers=2, trace=True))
    if len(result) > 1:
        result.append(Case("E0-repeat"))
    if phase in ("all", "6E.3"):
        result.extend([Case("F1", 32_768, 2, trace=True), Case("F4", 32_768, 3, trace=True),
                       Case("F2", 49_152, 2, trace=True), Case("F5", 98_304, trace=True)])
    return result


def partitions(games, workers):
    """Return contiguous disjoint global game ranges as (start, count) pairs."""
    return [(i * games // workers, (i + 1) * games // workers - i * games // workers)
            for i in range(workers)]


def check_coverage(lengths, case, batches=WINDOW):
    """Simulate immediate replacement to reject underfilled steady windows before compilation."""
    started = []
    for start, count in partitions(len(lengths), case.workers):
        shard = lengths[start:start + count]
        remaining = shard[:case.width].copy()
        cursor = case.width
        if cursor > count or np.any(shard <= 0):
            raise ValueError(f"{case.name}: insufficient valid trajectories")
        for _ in range(batches - 1):
            remaining -= 1
            vacant = remaining == 0
            stop = cursor + int(vacant.sum())
            if stop > count:
                raise ValueError(f"{case.name}: steady reference exhausted")
            remaining[vacant] = shard[cursor:stop]
            cursor = stop
        started.append(cursor)
    return started


def validate_trace(path, expected, start, count, width, batches):
    """Verify every accepted coordinate, ordering, choice and length in one shard."""
    with np.load(path) as data:
        ids, steps, trace = data["ids"], data["steps"], data["trace"]
    if ids.shape != steps.shape or trace.shape[:2] != ids.shape or ids.shape[1] != width:
        raise ValueError("Unexpected trace shape")
    seen = np.zeros(count, np.int32)
    for game_ids, turns, rows in zip(ids, steps, trace, strict=True):
        active = rows[:, 0].astype(bool)
        index = game_ids[active]
        local = index - start
        turn = turns[active]
        if (np.any(local < 0) or np.any(local >= count) or len(np.unique(index)) != len(index)
                or np.any(turn != seen[local]) or np.any(turn >= expected.shape[1])):
            raise ValueError("Invalid, duplicate or out-of-order game coordinate")
        packed = np.ones(len(index), np.uint64)
        for column in (1, 3, 4, 5, 6):
            packed = (packed << 8) | rows[active, column]
        if not np.array_equal(expected[index, turn], packed):
            raise ValueError("Decision differs from reference")
        seen[local] += 1
    if batches is None:
        if not np.array_equal(seen, np.count_nonzero(expected[start:start + count], axis=1)):
            raise ValueError("Incomplete trajectory coverage")
    elif len(trace) != batches or seen.sum() != width * batches:
        raise ValueError("Steady window was underfilled")
    return int(seen.sum())


def environment(workspace):
    """Set compilation and battle flags before the worker imports JAX."""
    values = settings(SimpleNamespace(cache=workspace / "cache/jax", backend="gpu"))
    values.update(NINJAX_SHARED_MOVE_CATALOGUE="1", NINJAX_COMPACT_ROUTING="1",
                  NINJAX_COMPACT_STAT_EFFECTS="0", NINJAX_COMPACT_SAVED_MOVES="0",
                  NINJAX_ROUTE_R1="0", NINJAX_ROUTE_R2="0")
    return values


def main():
    """Print a dry run by default, or execute verified width groups serially."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workspace", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--phase", choices=PHASES, default="all")
    parser.add_argument("--execute", action="store_true")
    args = parser.parse_args()
    workspace = args.workspace.resolve()
    output = args.output.resolve()
    plan = cases(args.phase)
    widths = list(dict.fromkeys(case.width for case in plan))
    flags = environment(workspace)
    manifest = dict(phase=args.phase, cases=[asdict(case) for case in plan], width_groups=widths,
                    control="E0 = F0", damage="A7-1024", environment=flags, complete_games=GAMES,
                    complete_decisions=DECISIONS, steady_games=EXTENDED, steady_batches=WINDOW,
                    trace_batches=[30, 31], seed=904200)
    print(json.dumps(manifest, indent=2), flush=True)
    if not args.execute:
        return
    started = perf_counter()
    output.mkdir(parents=True, exist_ok=False)
    save_json(output / "plan.json", manifest)
    results = []
    for width in widths:
        subprocess.run([sys.executable, "-u", "-m", "tools.phase_six_e_worker",
                        str(workspace), str(output), str(width)], check=True, env={**os.environ, **flags})
        results.extend(json.loads((output / str(width) / "results.json").read_text()))
        save_json(output / "validated.json", results)
    if len(results) != 2 * len(plan):
        raise RuntimeError("Missing Phase 6E measurements")
    gaps = {}
    for case in plan:
        if case.trace:
            path = output / str(case.width) / "traces" / case.name / "trace-summary.json"
            summary = json.loads(path.read_text())
            limits = summary.get("limitations", {})
            if (not summary.get("devices") or not summary.get("kernels_by_name")
                    or limits.get("transfer_bytes_incomplete") or limits.get("no_transfers_seen")):
                gaps[case.name] = summary.get("error") or limits or "No device events"
    save_json(output / "complete.json", dict(wall_seconds=perf_counter() - started, windows=len(results),
                                             profiling_gaps=gaps))
    if gaps:
        print(f"Profiling incomplete for {list(gaps)}. See complete.json.", flush=True)


if __name__ == "__main__":
    main()
