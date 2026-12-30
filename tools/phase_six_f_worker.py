"""Measure Phase 6F variants with one staged session per event shape."""
from functools import partial
import json
import os
from pathlib import Path
import sys
from time import perf_counter
from types import SimpleNamespace

import jax
import numpy as np

from ninjax.records.events import CAPACITY, PACKED_EVENTS, RECORD_EVENTS
from tools import phase_six_f_hits as hits, phase_six_f_status as status
from tools.event_rollout_common import parity_cache_stats
from tools.phase_six_a import Session, save_json, source_state
from tools.phase_six_e import Case, check_coverage, environment
from tools.phase_six_e_monitor import Monitor
from tools.phase_six_e_worker import Window, build, load_inputs
from tools.phase_six_f import STATUS_CAPACITY, WIDTH
from tools.phase_six_runner import Compiler, compare_outputs

CONTROL = ("A7", 1024)
NARROW = ("A7-narrow", 1024)


def status_call(*values, context_size, executable):
    """Restore the untouched context as in the compact control adapter."""
    return values[:context_size] + tuple(executable.flat(*values))


class Trial(Window):
    """Keep host markers identical across controls and candidates."""

    def configure(self, options):
        """Enable profiler ranges only in a separate short capture."""
        options.defer_refill = self.case.name.endswith("-defer_refill")
        options.host_markers = True
        options.annotate_host = self.kind == "profile"


class Diagnostic(Trial):
    """Observe real full-suite routes outside throughput and profiler windows."""

    def factory(self, state, action, report_path):
        """Keep counters and parity checks private to each shard."""
        return partial(self.session.step, config=CONTROL,
                       tap=partial(self.tap, directory=report_path.parent, verified=set()))

    def tap(self, name, tree, run, *values, directory, verified):
        """Check all stage outputs on the first live input and retain lane counts."""
        result = run(*values)
        if name not in self.probes:
            return result
        summary = jax.device_get(self.probes[name](*values))
        row = {key: np.asarray(value).tolist() for key, value in summary.items()}
        live = row["eligible"] if name == "status" else row["initial_continuation_count"]
        if live and name not in verified:
            for label, candidate in self.checks[name].items():
                differences = compare_outputs(tuple(result), tuple(candidate(*values)))
                if differences:
                    raise ValueError(f"{label} differs at {differences[:5]}")
            verified.add(name)
            row["parity"] = list(self.checks[name])
        with (directory / f"{name}.jsonl").open("a") as stream:
            stream.write(json.dumps(row) + "\n")
        return result


def activate(session, original, variant, *, capacity=STATUS_CAPACITY):
    """Reuse the full schedule and replace only the experimental route."""
    session.case = NARROW if variant == "narrow_hits" else CONTROL
    session.prepare(session.case)
    session.compiled = original
    if variant in ("pending_event", "narrow_stat", "compact_lanes"):
        tree, example = session.layouts["status"]
        function = partial(status.flat_status, tree=tree, variant=variant, capacity=capacity)
        executable = session.compile_helper(variant, function, *example)
        adapter = partial(status_call, context_size=tree.children()[0].num_leaves, executable=executable)
        setup, queued, end = original
        session.compiled = setup, tuple((name, adapter if name == "status" else run)
                                        for name, run in queued), end
        return adapter


def diagnose(session, monitor, original, names, adapters, bank, expected, seed):
    """Compile probes once and replay both F1 shards including their tails."""
    activate(session, original, "control")
    trial = Diagnostic(session, monitor, Case("F1-diagnostics", WIDTH, 2), "complete")
    trial.probes, trial.checks = {}, {}
    for name in names:
        tree, example = session.layouts[name]
        module = status if name == "status" else hits
        trial.probes[name] = session.compile_helper(
            f"diagnose-{name}", partial(module.flat_diagnostics, tree=tree), *example)
        trial.checks[name] = adapters if name == "status" else {"narrow_hits": session.variants[NARROW]}
    trial.measure(bank, expected, seed)
    for index in range(trial.case.workers):
        for name in names:
            path = trial.output / str(index) / f"{name}.jsonl"
            if not any(json.loads(line).get("parity") for line in path.read_text().splitlines()):
                raise RuntimeError(f"No live parity sample in {path}")


def main():
    """Build each distinct stage once and retain telemetry even on failure."""
    started = perf_counter()
    workspace, output = map(Path, sys.argv[1:3])
    plan = json.loads((output / "plan.json").read_text())
    group = next(g for g in plan["groups"] if g["name"] == sys.argv[3])
    widths = {entry["schedule"]["width"] for entry in group["cases"]}
    if len(widths) != 1:
        raise ValueError("One static width required per session")
    width = widths.pop()
    capacity = plan["status_capacity"]
    if capacity != width // 4:
        raise ValueError("Unexpected status bucket")
    root = output / group["name"]
    root.mkdir()
    monitor = Monitor(root).start()
    compiler = Compiler(checkpoint=monitor.checkpoint)
    session = Session(SimpleNamespace(mode="validate", width=width, output=root, a5_base="A2"),
                      jax, compiler)
    session.case = CONTROL
    setup = None
    try:
        flags = environment(workspace)
        flags["NINJAX_BENCH_EVENT_CAPACITY"] = str(group["capacity"])
        if (any(os.environ.get(k) != v for k, v in flags.items()) or CAPACITY != group["capacity"]
                or not PACKED_EVENTS or not RECORD_EVENTS or not jax.config.jax_enable_compilation_cache
                or jax.default_backend() != "gpu"
                or Path(jax.config.jax_compilation_cache_dir) != workspace / "cache/jax"):
            raise RuntimeError("Invalid Phase 6F configuration")
        device = jax.devices()[0]
        monitor.checkpoint("runtime", device=device.device_kind, jax_version=jax.__version__,
                           platform=device.client.platform_version, affinity=sorted(os.sched_getaffinity(0)),
                           flags=flags, explain_cache_misses=jax.config.jax_explain_cache_misses)
        source_state(root)
        bank, expected, seed = load_inputs(workspace, monitor)
        lengths = np.count_nonzero(expected, axis=1)
        cases = [(c["variant"], Case(**c["schedule"])) for c in group["cases"]]
        save_json(root / "coverage.json", {c.name: check_coverage(lengths, c) for _, c in cases})
        setup = perf_counter() - started
        build(session, bank, seed, monitor)
        original = session.compiled
        results, adapters = [], {}
        for variant, case in cases:
            adapter = activate(session, original, variant, capacity=capacity)
            if adapter is not None:
                adapters[variant] = adapter
            for kind in plan["windows"]:
                row = Trial(session, monitor, case, kind).measure(bank, expected, seed)
                row["status_capacity"] = capacity if variant == "compact_lanes" else 0
                results.append(row)
                save_json(root / "results.json", results)
        for variant, case in cases:
            if case.trace:
                activate(session, original, variant, capacity=capacity)
                Trial(session, monitor, case, "profile").measure(bank, expected, seed)
        if group["probes"]:
            diagnose(session, monitor, original, group["probes"], adapters, bank, expected, seed)
    finally:
        compiler.close()
        monitor.stop()
        save_json(root / "session.json", dict(wall_seconds=perf_counter() - started,
                  parity_cache=parity_cache_stats(), setup_seconds=setup, control_build_seconds=session.compile_seconds,
                  control_cache_events=session.baseline_cache_events, warmup_seconds=session.warmup,
                  variant_stages=compiler.report, cache_events=dict(compiler.events)))


if __name__ == "__main__":
    main()
