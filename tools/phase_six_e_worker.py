"""Run every compatible Phase 6E schedule with one warmed executable set."""
from concurrent.futures import ThreadPoolExecutor
from functools import partial
import json
import os
from pathlib import Path
import sys
from threading import Barrier
from time import perf_counter
from types import SimpleNamespace

import jax
import numpy as np

from ninjax.records.events import CAPACITY, PACKED_EVENTS, RECORD_EVENTS
from tools.event_refill import collect_refill
from tools.event_rollout_common import initialize, parity_cache_stats, select, SCHEDULE_IDS
from tools.event_team_bank import catalogue_bank, gather_teams, load_bank
from tools.phase_four import compare, trajectory_table
from tools.phase_six_a import Session, save_json, source_state
from tools.phase_six_e import (Case, DECISIONS, EXTENDED, GAMES, WINDOW, check_coverage,
                               environment, partitions, validate_trace)
from tools.phase_six_e_monitor import Monitor, summarize_samples
from tools.phase_six_runner import Compiler


def load_inputs(workspace, monitor):
    """Check provenance and exact trajectory agreement before building GPU stages."""
    manifest = (workspace / "bank/manifest.json").read_bytes()
    for name in ("reference", "steady-reference"):
        if (workspace / name / "bank.json").read_bytes() != manifest:
            raise ValueError(f"Bank mismatch for {name}")
    metadata = json.loads(manifest)
    if metadata["seed"] != 904200 or metadata["games"] < EXTENDED:
        raise ValueError("Unexpected game bank")
    bank = catalogue_bank(load_bank(workspace / "bank"))
    monitor.checkpoint("catalogue_loaded", fingerprint=bank[1].catalogue.fingerprint)
    original = trajectory_table(workspace / "reference", GAMES)
    extended = trajectory_table(workspace / "steady-reference", EXTENDED)
    if (np.count_nonzero(original) != DECISIONS or np.count_nonzero(extended) != 10_543_914
            or compare(original, extended[:GAMES]) != (0, 0)):
        raise ValueError("Unexpected Phase 6E reference")
    monitor.checkpoint("references_loaded")
    return bank, extended, metadata["seed"]


def build_example(width, bank, seed, monitor):
    """Prepare one immutable full-width example for compatible staged builds."""
    ids = np.arange(width, dtype=np.int32)
    state, legal, tera = initialize(gather_teams(bank, ids), ids, seed)
    action = select(state, legal, tera, ids, SCHEDULE_IDS[ids % len(SCHEDULE_IDS)], seed, np.zeros_like(ids))
    jax.block_until_ready((state, action))
    monitor.checkpoint("example_ready")
    return state, action


def build(session, bank, seed, monitor):
    """Build before any concurrent submissions, releasing example states on return."""
    state, action = build_example(session.options.width, bank, seed, monitor)
    session.factory(state, action, session.options.output / "compile.json")
    monitor.checkpoint("stages_warmed")


class Window:
    """Coordinate simultaneous rollout starts and separate short profiling replays."""

    def __init__(self, session, monitor, case, kind):
        """Use distinct barriers for timing boundaries and profiling boundaries."""
        self.session, self.monitor, self.case, self.kind = session, monitor, case, kind
        self.output = session.options.output / case.name / kind
        self.boundaries = iter(("window_start", "window_end"))
        self.barrier = Barrier(case.workers, action=self.boundary)
        self.capture = Barrier(case.workers, action=self.toggle_trace)
        self.tracing = False

    def boundary(self):
        """Checkpoint only when every worker has warmed or finished."""
        self.monitor.checkpoint(next(self.boundaries), case=self.case.name, window=self.kind)

    def toggle_trace(self):
        """Start and stop one process-wide profiler for all simultaneous workers."""
        if self.tracing:
            self.monitor.stop_trace()
        else:
            self.monitor.start_trace(self.case.name)
        self.tracing = not self.tracing

    def hook(self, iteration, active):
        """Capture two fully occupied steps with both replacement and stepping enabled."""
        if iteration in (30, 32):
            self.capture.wait()

    def factory(self, state, action, report_path):
        """Reuse the existing step without mutating shared session state."""
        annotation = jax.profiler.TraceAnnotation if self.kind == "profile" else None
        return partial(self.session.step, config=self.session.case, annotate=annotation)

    def configure(self, options):
        """Allow derived experiments to instrument or defer a refill fence."""

    def shard(self, index, start, count, bank, seed, batches):
        """Run one independent game partition, aborting peers on any failure."""
        try:
            directory = self.output / str(index)
            directory.mkdir(parents=True)
            options = SimpleNamespace(output=directory, width=self.case.width, games=count,
                                      game_start=start, target=10_000_000, steady_batches=batches,
                                      refill_chunk=self.case.chunk, async_pool=self.case.async_pool,
                                      async_pool_chunks=4, measure_batch_latency=True, collect_host_timing=True,
                                      batch_hook=self.hook if self.kind == "profile" else None,
                                      start_barrier=self.barrier)
            self.configure(options)
            collect_refill(options, bank, count, seed, runner_factory=self.factory)
            return json.loads((directory / "summary.json").read_text())
        except BaseException:
            self.barrier.abort()
            self.capture.abort()
            raise

    def measure(self, bank, expected, seed):
        """Use elapsed wall time across workers and verify all accepted decisions."""
        batches = {"complete": None, "steady": WINDOW, "profile": 33}[self.kind]
        games = GAMES if batches is None else EXTENDED
        shards = partitions(games, self.case.workers)
        start_time = perf_counter()
        parity_before = parity_cache_stats()
        self.monitor.checkpoint("window_setup", case=self.case.name, window=self.kind)
        with ThreadPoolExecutor(max_workers=self.case.workers) as pool:
            tasks = [pool.submit(self.shard, i, start, count, bank, seed, batches)
                     for i, (start, count) in enumerate(shards)]
            rows = [task.result() for task in tasks]
        parity_after = parity_cache_stats()
        validation_started = perf_counter()
        decisions = 0
        shard_validation_seconds = []
        for i, ((start, count), row) in enumerate(zip(shards, rows, strict=True)):
            shard_started = perf_counter()
            accepted = validate_trace(self.output / str(i) / "refill-trace.npz", expected,
                                      start, count, self.case.width, batches)
            if (not row["complete"] or row["parity_leaves"] != self.session.output_tree.num_leaves
                    or accepted != row["pooled"]["decisions"] or not row["cache"]):
                raise ValueError(f"Invalid rollout for {self.case.name}/{self.kind}/{i}")
            decisions += accepted
            shard_validation_seconds.append(perf_counter() - shard_started)
        if batches is None and decisions != DECISIONS:
            raise ValueError("Complete suite decision count mismatch")
        validation_seconds = perf_counter() - validation_started
        seconds = max(r["timed_end"] for r in rows) - min(r["timed_start"] for r in rows)
        result = dict(case=self.case.name, window=self.kind, width=self.case.width, workers=len(rows),
                      decisions=decisions, active_fraction=decisions / sum(r["lane_slots"] for r in rows),
                      replays=sum(r["replayed"] for r in rows), total_seconds=perf_counter() - start_time,
                      timed_seconds=seconds, decisions_per_second=decisions / seconds if self.kind != "profile" else None,
                      cache_events=dict(self.session.compiler.events),
                      validation_seconds=validation_seconds,
                      shard_validation_seconds=shard_validation_seconds,
                      shard_overhead_seconds=[r.get("overhead_seconds") for r in rows],
                      parity_cache=dict(before=parity_before, after=parity_after,
                                        delta={key: parity_after[key] - parity_before[key]
                                               for key in parity_after}))
        result["timed_start"] = min(r["timed_start"] for r in rows)
        result["timed_end"] = max(r["timed_end"] for r in rows)
        samples = self.session.options.output / "samples.jsonl"
        if samples.exists():
            result["telemetry"] = summarize_samples(samples, result["timed_start"], result["timed_end"])
        self.monitor.checkpoint("window_validated", **result)
        save_json(self.output / "validated.json", result)
        print(json.dumps(result), flush=True)
        return result


def main():
    """Reject inconsistent runtime settings and keep partial evidence after failure."""
    started = perf_counter()
    workspace, output = map(Path, sys.argv[1:3])
    width = int(sys.argv[3])
    plan = json.loads((output / "plan.json").read_text())
    group = [Case(**item) for item in plan["cases"] if item["width"] == width]
    root = output / str(width)
    root.mkdir()
    monitor = Monitor(root).start()
    compiler = Compiler(checkpoint=monitor.checkpoint)
    options = SimpleNamespace(mode="validate", width=width, output=root, a5_base="A2")
    session = Session(options, jax, compiler)
    session.case = ("A7", 1024)
    setup = None
    try:
        flags = environment(workspace)
        if (not group or any(os.environ.get(k) != v for k, v in flags.items())
                or CAPACITY != 32 or not PACKED_EVENTS or not RECORD_EVENTS
                or not jax.config.jax_enable_compilation_cache or jax.default_backend() != "gpu"
                or Path(jax.config.jax_compilation_cache_dir) != workspace / "cache/jax"):
            raise RuntimeError("Invalid Phase 6E GPU, cache or battle configuration")
        device = jax.devices()[0]
        monitor.checkpoint("runtime", device=device.device_kind, jax_version=jax.__version__,
                           platform=device.client.platform_version, affinity=sorted(os.sched_getaffinity(0)))
        source_state(root)
        bank, expected, seed = load_inputs(workspace, monitor)
        lengths = np.count_nonzero(expected, axis=1)
        save_json(root / "coverage.json", {case.name: check_coverage(lengths, case) for case in group})
        setup = perf_counter() - started
        build(session, bank, seed, monitor)
        results = []
        for case in group:
            for kind in ("steady", "complete"):
                result = Window(session, monitor, case, kind).measure(bank, expected, seed)
                results.append(result)
                save_json(root / "results.json", results)
        # Profiler overhead and memory high-water marks cannot affect subsequent timed trials.
        for case in group:
            if case.trace:
                Window(session, monitor, case, "profile").measure(bank, expected, seed)
    finally:
        compiler.close()
        monitor.stop()
        save_json(root / "session.json", dict(wall_seconds=perf_counter() - started,
                  setup_seconds=setup, control_build_seconds=session.compile_seconds,
                  control_cache_events=session.baseline_cache_events, warmup_seconds=session.warmup,
                  variant_stages=compiler.report, cache_events=dict(compiler.events)))


if __name__ == "__main__":
    main()
