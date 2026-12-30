"""Plan Phase 6F in compatible executable groups before importing JAX."""
import argparse
from dataclasses import asdict
import json
import os
from pathlib import Path
import subprocess
import sys
from time import perf_counter

from tools.phase_six_a import save_json
from tools.phase_six_e import Case, DECISIONS, GAMES, environment

WIDTH = 32_768
PHASES = ("all", "6F.1", "6F.2", "6F.3", "6F.4")
STATUS_CAPACITY = 8192
STATUS_CHECKS = ("status-check", "status-profile", "status-check-f4")


def status_plan(phase):
    """Alternate three matched pairs, optionally profiling just the final pair."""
    width, workers = (WIDTH, 3) if phase == "status-check-f4" else (65_536, 1)
    cases = []
    for pair in range(1, 4):
        order = ("control", "compact_lanes")
        for variant in order if pair % 2 else reversed(order):
            case = Case(f"pair-{pair}-{variant}", width, workers,
                        trace=phase == "status-profile" and pair == 3)
            cases.append(dict(variant=variant, schedule=asdict(case)))
    return [dict(name="main", capacity=32, cases=cases, probes=[])]


def group_plan(phase):
    """Bracket compatible variants and isolate shape changes and cache restarts."""
    if phase in STATUS_CHECKS:
        return status_plan(phase)
    if phase not in PHASES:
        raise ValueError(phase)
    enabled = set(PHASES[1:]) if phase == "all" else {phase}
    variants = ["control"]
    if "6F.1" in enabled:
        variants.append("pending_event")
    if "6F.2" in enabled:
        variants.append("narrow_hits")
    if "6F.3" in enabled:
        variants.extend(("narrow_stat", "compact_lanes"))
    if "6F.4" in enabled:
        variants.append("defer_refill")
    if len(variants) > 1:
        variants.append("repeat")
    groups = [("main", 32, variants)]
    if "6F.1" in enabled:
        groups.append(("packed24", 24, ["events24"]))
    if "6F.4" in enabled or "6F.1" in enabled:
        groups.append(("restart", 32, ["restart"]))
    result = []
    for name, capacity, variants in groups:
        cases = []
        for variant in variants:
            for layout, workers in (("F1", 2), ("F4", 3)):
                profile = variant not in ("repeat", "restart") and (
                    layout == "F4" or variant in ("control", "defer_refill"))
                case = Case(f"{layout}-{variant}", WIDTH, workers, trace=profile)
                cases.append(dict(variant=variant, schedule=asdict(case)))
        probes = []
        if name == "main":
            if "6F.2" in enabled:
                probes.append("damage")
            if enabled & {"6F.1", "6F.3"}:
                probes.append("status")
        result.append(dict(name=name, capacity=capacity, cases=cases, probes=probes))
    return result


def main():
    """Execute groups sequentially with one shared cache and validate coverage."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--phase", choices=PHASES + STATUS_CHECKS, default="all")
    parser.add_argument("--workspace", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--execute", action="store_true")
    args = parser.parse_args()
    workspace, output = args.workspace.resolve(), args.output.resolve()
    groups = group_plan(args.phase)
    flags = environment(workspace)
    width = groups[0]["cases"][0]["schedule"]["width"]
    windows = ["complete"] if args.phase in STATUS_CHECKS else ["complete", "steady"]
    if args.phase == "status-check-f4":
        windows.append("steady")
    plan = dict(phase=args.phase, groups=groups, environment=flags, games=GAMES, decisions=DECISIONS,
                seed=904200, damage_capacity=1024, status_capacity=width // 4,
                windows=windows, profile_iterations=[30, 31] if any(
                    case["schedule"]["trace"] for g in groups for case in g["cases"]) else [])
    print(json.dumps(plan, indent=2), flush=True)
    if not args.execute:
        return
    started = perf_counter()
    output.mkdir(parents=True, exist_ok=False)
    save_json(output / "plan.json", plan)
    results, gaps = [], []
    for group in groups:
        name = group["name"]
        env = dict(os.environ, **flags)
        env.update(NINJAX_BENCH_EVENT_CAPACITY=str(group["capacity"]),
                   JAX_EXPLAIN_CACHE_MISSES="true" if name == "restart" else os.getenv("JAX_EXPLAIN_CACHE_MISSES", "false"))
        subprocess.run([sys.executable, "-u", "-m", "tools.phase_six_f_worker",
                        str(workspace), str(output), name], check=True, env=env)
        root = output / name
        rows = json.loads((root / "results.json").read_text())
        expected = {(c["schedule"]["name"], k) for c in group["cases"] for k in plan["windows"]}
        if len(rows) != len(expected) or {(r["case"], r["window"]) for r in rows} != expected:
            raise RuntimeError(f"Incomplete {name} results")
        for entry in group["cases"]:
            case = Case(**entry["schedule"])
            if case.trace:
                summary = json.loads((root / "traces" / case.name / "trace-summary.json").read_text())
                limits = summary.get("limitations", {})
                if (not summary.get("devices") or not summary.get("kernels_by_name")
                        or limits.get("transfer_bytes_incomplete") or limits.get("no_transfers_seen")):
                    gaps.append(case.name)
        results.extend(rows)
        save_json(output / "validated.json", results)
    save_json(output / "complete.json", dict(windows=len(results), profiling_gaps=gaps,
                                             wall_seconds=perf_counter() - started))
    if gaps:
        print(f"Incomplete profiling for {gaps}", flush=True)


if __name__ == "__main__":
    main()
