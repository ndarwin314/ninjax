"""Run cold staged-step benchmarks serially and retain each width's evidence."""

import argparse
import csv
import json
import os
from pathlib import Path
import platform
import shutil
import subprocess
import sys
from time import perf_counter


def arguments():
    """Select a doubling sweep and a new results directory."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--first-width", type=int, default=32)
    parser.add_argument("--max-width", type=int, default=4096, help="Safety cap for the doubling sweep")
    parser.add_argument("--backend", choices=("gpu", "cpu"), default="gpu")
    parser.add_argument("--timeout", type=int, default=1800, help="Seconds allowed per width")
    parser.add_argument("--rss-limit-mib", type=int, default=6656, help="Host RSS limit per width, or 0 to disable")
    options = parser.parse_args()
    if not 1 <= options.first_width <= options.max_width or options.timeout < 1:
        parser.error("Require positive widths in ascending order and a positive timeout")
    if options.rss_limit_mib < 0:
        parser.error("RSS limit must be nonnegative")
    return options


def run_width(options, width, environment):
    """Keep the partial report and process log even when a width fails."""
    report_path = options.output / f"width-{width}.json"
    command = [sys.executable, "-m", "tools.benchmark_staged_step", "--backend", options.backend,
               "--target", "step", "--mapping", "vmap", "--batch-size", str(width),
               "--workload", "mixed", "--inflight", "1", "--latency-samples", "21",
               "--seconds", "10",
               "--rss-limit-mib", str(options.rss_limit_mib),
               "--output", str(report_path)]
    start = perf_counter()
    with report_path.with_suffix(".log").open("w") as log:
        try:
            result = subprocess.run(command, env=environment, stdout=log, stderr=subprocess.STDOUT,
                                    timeout=options.timeout, check=False)
            status = str(result.returncode)
        except subprocess.TimeoutExpired:
            status = "timeout"
    elapsed = perf_counter() - start
    report = json.loads(report_path.read_text()) if report_path.exists() else {}
    latency = report.get("synchronized_latency_ms", {})
    throughput = report.get("throughput", {})
    stages = report.get("stages", {})
    compile_times = [stage["backend_compile_seconds"] for stage in stages.values()
                     if "backend_compile_seconds" in stage]
    return {
        "width": width, "exit_status": status, "phase": report.get("phase"),
        "wall_seconds": elapsed, "backend_compile_seconds": sum(compile_times) if compile_times else None,
        "peak_rss_mib": report.get("peak_rss_mib"), "p50_ms": latency.get("p50"),
        "p95_ms": latency.get("p95"), "accepted_decisions_per_second": throughput.get("work_units_per_second"),
        "accepted_per_invocation": throughput.get("active_units_per_invocation"),
        "parity_leaves": report.get("parity_leaves"),
    }


def main():
    """Write machine metadata and update the comparison after each process."""
    options = arguments()
    options.output.mkdir(parents=True)
    environment = os.environ.copy()
    for name in ("XLA_FLAGS", "JAX_COMPILATION_CACHE_DIR"):
        environment.pop(name, None)
    environment.update(JAX_ENABLE_COMPILATION_CACHE="false",
                       JAX_PLATFORMS="cuda,cpu" if options.backend == "gpu" else "cpu",
                       XLA_PYTHON_CLIENT_PREALLOCATE="false")
    metadata = {**vars(options), "output": str(options.output), "python": sys.version,
                "platform": platform.platform(), "persistent_cache_enabled": False,
                "xla_flags": "", "workload": "staged-step mixed vmap"}
    if options.backend == "gpu" and (smi := shutil.which("nvidia-smi")):
        result = subprocess.run([smi, "--query-gpu=name,uuid,pci.bus_id,driver_version,memory.total",
                                 "--format=csv"], capture_output=True, text=True, timeout=15, check=False)
        metadata["nvidia_smi"] = result.stdout or result.stderr
    report_path = options.output / "sweep.json"
    report_path.write_text(json.dumps(metadata, indent=2) + "\n")
    best = None
    plateau_baseline = 0
    widths_without_gain = 0
    stop_reason = "maximum_width"
    width = options.first_width
    with (options.output / "comparison.csv").open("w", newline="") as output:
        while width <= options.max_width:
            row = run_width(options, width, environment)
            if width == options.first_width:
                writer = csv.DictWriter(output, fieldnames=list(row))
                writer.writeheader()
            writer.writerow(row)
            output.flush()
            print(json.dumps(row), flush=True)
            rate = row["accepted_decisions_per_second"]
            if row["exit_status"] != "0" or row["phase"] != "complete" or not rate:
                stop_reason = "width_failed"
                break
            if best is None or rate > best["accepted_decisions_per_second"]:
                best = row
            if rate >= plateau_baseline * 1.03:
                plateau_baseline = rate
                widths_without_gain = 0
            else:
                widths_without_gain += 1
                if widths_without_gain == 2:
                    stop_reason = "throughput_plateau"
                    break
            width *= 2
    metadata.update(best_measured=best, stop_reason=stop_reason,
                    minimum_material_gain_percent=3, consecutive_widths_to_stop=2)
    report_path.write_text(json.dumps(metadata, indent=2) + "\n")
    return int(stop_reason == "width_failed")


if __name__ == "__main__":
    sys.exit(main())
