"""Prepare or run Phase 6A matched whole-step damage experiments."""
import argparse
from collections import Counter
from functools import partial
import csv
import hashlib
from importlib.metadata import version
import json
import os
from pathlib import Path
import pickle
import platform
import resource
import subprocess
import tarfile
from time import perf_counter
from types import SimpleNamespace

import numpy as np


GAMES = 98_304
CPU_FLAG = "--xla_backend_extra_options=xla_cpu_small_while_loop_byte_threshold=65536"
ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CAPTURE = (0, 80, 250)
IMPLEMENTED = ("A0", "A1", "A2", "A3", "A4", "A5")
FOLLOWUP = ("A6", "A7", "A8")
COMPACT_CASES = ("A2", "A3", "A5", *FOLLOWUP)
COMPACTION_FLAGS = ("NINJAX_COMPACT_STAT_EFFECTS", "NINJAX_COMPACT_SAVED_MOVES",
                    "NINJAX_COMPACT_ROUTING", "NINJAX_SHARED_MOVE_CATALOGUE",
                    "NINJAX_ROUTE_R1", "NINJAX_ROUTE_R2")


def settings(options):
    """Apply the testing compiler flags while preserving configured CUDA flags."""
    flags = os.environ.get("XLA_FLAGS", "").strip()
    if "xla_cpu_small_while_loop_byte_threshold" not in flags:
        if flags and not flags.startswith("-"):
            raise ValueError("Include the CPU testing threshold in the XLA flags file")
        flags = " ".join(filter(None, (flags, CPU_FLAG)))
    return {"XLA_FLAGS": flags, "JAX_ENABLE_COMPILATION_CACHE": "true",
            "JAX_COMPILATION_CACHE_DIR": str(options.cache.resolve()),
            "JAX_PLATFORMS": "cuda,cpu" if options.backend == "gpu" else "cpu",
            "NINJAX_BENCH_PACKED_EVENTS": "1", "NINJAX_BENCH_EVENT_CAPACITY": "32",
            "XLA_PYTHON_CLIENT_PREALLOCATE": "false",
            "XLA_PYTHON_CLIENT_MEM_FRACTION": os.environ.get("XLA_PYTHON_CLIENT_MEM_FRACTION", ".90")}


def configurations(options):
    """Include the A0 control unless validation explicitly selects candidates alone."""
    if getattr(options, "followup", False):
        return [("A0", 0), ("A2", 256), ("A2", 1024), *((name, 1024) for name in FOLLOWUP)]
    controls = () if getattr(options, "candidate_only", False) else ("A0",)
    cases = list(dict.fromkeys((*controls, *(options.case or IMPLEMENTED))))
    return [(case, capacity) for case in cases
            for capacity in (dict.fromkeys(options.compact) if case in COMPACT_CASES else [0])]


def validation_windows(options):
    """Keep the original complete suite separate from the optional longer steady suite."""
    if options.both_windows:
        return [(options.steady_batches or 160, options.steady_games or options.games),
                (None, options.games)]
    return [(options.steady_batches, options.games)]


def label(config):
    """Name a configuration without displaying A1's unused index capacity."""
    case, capacity = config
    return f"{case}-{capacity}" if case in COMPACT_CASES else case


def save_json(path, value):
    """Save one structured experiment artifact."""
    path.write_text(json.dumps(value, indent=2) + "\n")


def source_state(output):
    """Archive source fingerprints and Git differences when Git is available."""
    files = sorted(p for folder in ("ninjax", "tools") for p in (ROOT / folder).rglob("*")
                   if p.is_file() and "__pycache__" not in p.parts)
    digest = {str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest() for p in files}
    save_json(output / "source-hashes.json", digest)
    try:
        revision = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
        status = subprocess.check_output(["git", "status", "--short"], cwd=ROOT, text=True)
        diff = subprocess.check_output(["git", "diff", "--binary", "HEAD", "--", "ninjax", "tools", "docs"],
                                       cwd=ROOT)
        untracked = subprocess.check_output(["git", "ls-files", "--others", "--exclude-standard", "-z",
                                             "--", "ninjax", "tools", "docs"], cwd=ROOT)
    except (OSError, subprocess.CalledProcessError):
        return {"revision": os.environ.get("NINJAX_SOURCE_REVISION"), "working_tree": None}
    (output / "source.patch").write_bytes(diff)
    with tarfile.open(output / "untracked-source.tar.gz", "w:gz") as archive:
        for path in filter(None, os.fsdecode(untracked).split("\0")):
            archive.add(ROOT / path, arcname=path, recursive=False)
    return {"revision": revision, "working_tree": status.splitlines()}


class Session:
    """Compile one control schedule and hold its reusable candidate stages."""

    def __init__(self, options, jax, compiler):
        self.options, self.jax, self.compiler = options, jax, compiler
        self.compiled = None
        self.helpers = {}
        self.warmup = {}
        self.compile_seconds = 0.0
        self.baseline_cache_events = {}
        self.variants = {}
        self.case = ("A0", 0)

    def compile_helper(self, name, function, *example):
        """Retain shared executable objects for the life of the session."""
        if name not in self.helpers:
            self.helpers[name] = self.compiler(name, function, *example)
        return self.helpers[name]

    def factory(self, state, action, report_path):
        """Return the same full-width staged schedule in each refill trial."""
        from ninjax.battle.environment import Battle
        from tools import benchmark_optimized_step as optimized, benchmark_staged_step as staged
        from tools.phase_six_runner import AbstractLeaf
        from tools.staged import staged_event_donation as donation
        if self.compiled is None:
            abstract = {}
            start = perf_counter()
            before = self.compiler.events.copy()
            def capture(name, tree, values):
                """Retain shape and dtype information without pinning routing buffers."""
                abstract[name] = tree, tuple(AbstractLeaf(self.jax.ShapeDtypeStruct(v.shape, v.dtype))
                                             for v in values)
            settings = SimpleNamespace(mapping="vmap", release_buffers=True, output=report_path,
                                       stage_pool=getattr(self.options, "stage_pool", None),
                                       status_capacity=getattr(self.options, "status_capacity", 0),
                                       cache_events=getattr(self.compiler, "events", None),
                                       checkpoint=getattr(self.compiler, "checkpoint", None))
            report = {"stages": {}, "batch_size": self.options.width, "persistent_cache_enabled": True}
            self.donation_modes = (donation.mode("damage"), donation.mode("finish"))
            report["donation"] = dict(damage=self.donation_modes[0], finish=self.donation_modes[1],
                                      caller_history=("shared" if self.donation_modes == ("off", "off")
                                                      else "private copy"))
            self.tree = self.jax.tree.structure((state, action))
            bound, self.output_tree = optimized.build(
                staged.step_stages(Battle()), (donation.copy_episode(state, donation.combined_mode()), action), settings, report,
                queue_only=False, capture_route=capture,
                experiment="route-compact" if os.environ.get("NINJAX_COMPACT_ROUTING") == "1" else "control")
            self.invoke, self.schedule, self.flags = bound.func, bound.args[1:], bound.keywords
            self.layouts = abstract
            self.compiled = self.schedule[0]
            self.baseline_cache_events = dict(self.compiler.events - before)
            self.compile_seconds = perf_counter() - start
        if self.options.mode == "validate" or getattr(self, "validating", False):
            self.prepare(self.case)
            start = perf_counter()
            warmed = self.jax.block_until_ready(self.step(state, action, config=self.case))
            self.warmup[str(report_path.parent.relative_to(self.options.output))] = perf_counter() - start
            if getattr(self.options, "warmup_check", None) is not None:
                self.options.warmup_check(warmed)
        return partial(self.step, config=self.case)

    def prepare(self, config):
        """Substitute just the damage route for the requested configuration."""
        from tools.phase_six_runner import build_damage
        if config[0] == "A0" or config in self.variants:
            return
        tree, example = self.layouts["damage"]
        control = dict(self.compiled[1])["damage"]
        self.variants[config] = build_damage(*config, tree, example, control, self.compile_helper,
                                             a5_base=self.options.a5_base)

    def step(self, state, action, *, config, tap=None, annotate=None, audit=None):
        """Run a whole staged step, optionally capturing diagnostics outside timing."""
        from tools.staged import staged_event_donation as donation
        if self.donation_modes != (donation.mode("damage"), donation.mode("finish")):
            raise ValueError("Donation modes cannot change while a staged session is active")
        if donation.mode("damage") != "off" and config[0] not in ("A7", "A7-narrow"):
            raise ValueError("Damage donation requires an A7 staged configuration")
        if tap is not None and donation.mode("damage") != "off":
            raise ValueError("Stage taps may retain donated damage inputs")
        state = donation.copy_episode(state, donation.combined_mode())
        leaves, tree = self.jax.tree.flatten((state, action))
        if tree != self.tree:
            raise ValueError("Replay input PyTree differs from the compiled step")
        setup, queued, end = self.compiled
        variant = self.variants.get(config)
        selected = []
        for name, run in queued:
            if name == "damage" and variant is not None:
                run = variant
            if tap is not None and name in self.layouts:
                run = partial(tap, name, self.layouts[name][0], run)
            selected.append((name, run))
        result = self.invoke(leaves, (setup, tuple(selected), end), *self.schedule[1:],
                             **self.flags, annotate=annotate, audit=audit)
        return self.output_tree.unflatten(result)


class Screen:
    """Replay selected real pre-step snapshots before advancing the baseline."""

    def __init__(self, options, session, cases):
        self.options, self.session, self.cases = options, session, cases
        self.rows = []
        self.seen = set()
        self.prepared = False

    def __call__(self, batch, inputs, masks, ids, steps, active, control):
        """Warm, verify, time and optionally profile matched replay cases."""
        if batch not in self.options.capture:
            return
        from tools.benchmark_gpu_telemetry import GpuTelemetry
        from tools.phase_six_runner import compare_outputs
        jax = self.session.jax
        destination = self.options.output / f"batch-{batch:05d}"
        destination.mkdir()
        np.savez_compressed(destination / "coordinates.npz", game_ids=ids, steps=steps, active=active,
                            actions=jax.device_get(inputs[1].encode()),
                            transformations=jax.device_get(inputs[1].transformation))
        if self.options.parity_lanes:
            count = min(self.options.parity_lanes, len(ids))
            positions = np.linspace(0, len(ids) - 1, count, dtype=np.int32)
            selected = jax.device_get(jax.tree.map(lambda value: value[positions], inputs))
            with (destination / "parity-input.pickle").open("wb") as target:
                pickle.dump(selected, target, protocol=5)
            np.savez_compressed(destination / "parity-coordinates.npz", positions=positions,
                                game_ids=ids[positions], steps=steps[positions], active=active[positions])
        if self.options.save_snapshots:
            from tools.benchmark_staged_optimizations import pack_device_leaves
            leaves, tree = jax.tree.flatten((inputs, masks))
            with (destination / "snapshot.pickle").open("wb") as target:
                pickle.dump((tree, pack_device_leaves(leaves)), target, protocol=5)
        if not self.prepared:
            for config in self.cases:
                self.session.prepare(config)
            self.prepared = True
        # Keep the parity reference in host RAM. Holding a second full battle
        # output on the GPU competes with candidate scratch buffers at batch 80.
        expected_device = jax.block_until_ready(control(*inputs))
        parity_leaves = len(jax.tree.leaves(expected_device))
        expected = jax.device_get(expected_device)
        del expected_device
        rows = {}
        for config in self.cases:
            start = perf_counter()
            result = jax.block_until_ready(self.session.step(*inputs, config=config))
            row = {"batch": batch, "case": label(config), "active_lanes": int(active.sum()),
                   "warmup_seconds": perf_counter() - start, "sample_seconds": [],
                   "parity_leaves": parity_leaves}
            differences = compare_outputs(expected, result)
            if differences:
                save_json(destination / "parity-failure.json", {"case": label(config), "leaves": differences})
                raise ValueError(f"{label(config)} differs from A0 at batch {batch}")
            rows[config] = row
            del result
        del expected
        device = jax.devices()[0]
        telemetry = GpuTelemetry(backend="nvidia") if device.platform == "gpu" else None
        if telemetry:
            telemetry.start()
        try:
            for index in range(self.options.samples):
                for config in self.cases if index % 2 == 0 else self.cases[::-1]:
                    started = perf_counter()
                    jax.block_until_ready(self.session.step(*inputs, config=config))
                    rows[config]["sample_seconds"].append(perf_counter() - started)
        finally:
            if telemetry:
                save_json(destination / "gpu-telemetry.json", telemetry.stop())
        for config, row in rows.items():
            samples = row["sample_seconds"]
            row["median_ms"] = float(1000 * np.median(samples))
            row["p95_ms"] = float(1000 * np.percentile(samples, 95))
            row["relative_to_a0"] = row["median_ms"] / (1000 * np.median(rows[("A0", 0)]["sample_seconds"]))
            stats = device.memory_stats()
            row["cumulative_allocator_peak_bytes"] = stats.get("peak_bytes_in_use") if stats else None
        self.rows.extend(rows.values())
        save_json(destination / "screen.json", list(rows.values()))
        self.seen.add(batch)
        if self.options.diagnostics or self.options.secondary_inputs:
            self.diagnose(inputs, destination)
        if self.options.profile and (self.options.profile_batch is None or batch == self.options.profile_batch):
            for config in self.cases:
                if self.options.profile_label and label(config) not in self.options.profile_label:
                    continue
                output = destination / "traces" / label(config)
                output.mkdir(parents=True)
                audit = []
                with jax.profiler.trace(str(output), create_perfetto_trace=True):
                    jax.block_until_ready(self.session.step(*inputs, config=config,
                                          annotate=jax.profiler.TraceAnnotation, audit=audit))
                save_json(output / "queue-audit.json", audit)
        print(f"Screened batch {batch} with {len(rows)} configurations", flush=True)

    def diagnose(self, inputs, destination):
        """Record per-pass lane counts, cursor distributions and stage times."""
        from tools import phase_six_runner as probes
        from tools.staged import staged_route_experiments as routes
        jax = self.session.jax
        rows, details = [], {}

        def tap(name, tree, execute, *values):
            """Synchronize each tapped stage in a separate diagnostic replay."""
            jax.block_until_ready(values)
            start = perf_counter()
            result = jax.block_until_ready(execute(*values))
            row = {"stage": name, "seconds": perf_counter() - start}
            mask = np.asarray(routes.route_eligible_mask(name, tree, *values))
            row["eligible_lanes"] = int(mask.sum())
            if self.options.diagnostics and name == "damage" and mask.any():
                route, eligible = probes.operands(tree.unflatten(values))
                probe = self.session.compile_helper("continuation-count", probes.continuation_count,
                                                    route, eligible)
                count = int(jax.device_get(probe(route, eligible)))
                row["a7_continuation_lanes"] = count
                row["a7_full_width_fallback"] = {
                    str(capacity): count > capacity for case, capacity in self.cases if case == "A7"}
                execute_diagnostic = self.session.compile_helper("damage-diagnostics", probes.diagnose_hits,
                                                                  route, eligible)
                data = jax.device_get(execute_diagnostic(route, eligible))
                data["eligible"] = mask
                attempts = data["attempted"]
                longest = int(attempts.max())
                iteration_slots = longest * mask.size
                row.update(attempted_by_iteration=[int(np.sum(attempts > i)) for i in range(10)],
                           longest_hit_sequence=longest,
                           full_width_attempt_slot_fraction=float(attempts.sum() / iteration_slots)
                           if iteration_slots else None,
                           successful_histogram=np.bincount(data["successful"][mask], minlength=11).tolist(),
                           damage_rules=dict(Counter(map(int, data["damage_rule"][mask]))),
                           power_rules=dict(Counter(map(int, data["power_rule"][mask]))))
                details.update({f"{len(rows)}_{key}": value for key, value in data.items()})
            if self.options.secondary_inputs and name == "damage" and mask.any():
                row["secondary_snapshot"] = self.secondary_snapshot(
                    probes.operands(tree.unflatten(values))[0], mask, destination / f"secondary-{len(rows)}.pickle")
            rows.append(row)
            return result

        self.session.step(*inputs, config=("A0", 0), tap=tap)
        save_json(destination / "route-diagnostics.json", rows)
        np.savez_compressed(destination / "hit-lanes.npz", **details)

    def secondary_snapshot(self, route, mask, path):
        """Capture a fixed-width sample of real post-hit secondary operands."""
        from tools.benchmark_staged_optimizations import pack_device_leaves
        from tools.phase_six_secondary import first_hit_inputs
        jax = self.session.jax
        limit = min(self.options.secondary_inputs, self.options.width)
        live = np.flatnonzero(mask)
        count = min(limit, live.size)
        selected = live[np.linspace(0, live.size - 1, count, dtype=int)]
        positions = np.pad(selected, (0, limit - count), constant_values=selected[0])
        packed = jax.tree.map(lambda value: value[positions], route)
        enabled = jax.device_put(np.arange(limit) < count)
        execute = self.session.compile_helper("capture-secondary-inputs", first_hit_inputs, packed, enabled)
        result, called = execute(packed, enabled)
        rows = np.flatnonzero(np.asarray(called))
        if rows.size == 0:
            return None
        leaves, tree = jax.tree.flatten(jax.tree.map(lambda value: value[rows], result))
        with path.open("wb") as target:
            pickle.dump((tree, pack_device_leaves(leaves), positions[rows]), target, protocol=5)
        return {"file": path.name, "lanes": len(rows), "sampled_damage_lanes": count}


def finalists(rows, cases):
    """Advance A0, A2 and the fastest follow-up that beats A2 on batch 80."""
    medians = {row["case"]: row["median_ms"] for row in rows if row["batch"] == 80}
    selected = [("A0", 0), ("A2", 1024)]
    candidates = [case for case in cases if case[0] in FOLLOWUP]
    if candidates:
        best = min(candidates, key=lambda case: medians[label(case)])
        if medians[label(best)] < medians["A2-1024"]:
            selected.append(best)
    return selected


def check_compact_bank(bank):
    """Reject move templates whose stat fields could overflow compact storage."""
    moves = bank[1]
    fields = (moves.boost_stat, moves.boost_stages, moves.self_stat, moves.self_stages,
              moves.secondaries.stats, moves.secondaries.stages,
              moves.secondaries.user_stats, moves.secondaries.user_stages)
    for field in fields:
        values = np.asarray(field)
        if np.any((values < -128) | (values > 127)):
            raise ValueError("Move bank contains stat metadata outside the int8 range")
    growth = np.asarray(moves.identifier).reshape(-1) == 74
    stages = np.asarray(moves.boost_stages).reshape((growth.size, -1))[growth]
    if np.any((stages < -64) | (stages > 63)):
        raise ValueError("Sunny Growth stat changes would overflow int8")


def run(options, environment, manifest):
    """Run matched replay or repeated seeded continuous refill in one process."""
    started = perf_counter()
    os.environ.update(environment)
    if hasattr(os, "sched_getaffinity") and options.cpu_count:
        os.sched_setaffinity(0, sorted(os.sched_getaffinity(0))[:options.cpu_count])
    options.cache.mkdir(parents=True, exist_ok=True)
    import jax
    from ninjax.records.events import CAPACITY, PACKED_EVENTS, RECORD_EVENTS
    from tools.event_refill import collect_refill
    from tools.event_rollout_common import parity_cache_stats
    from tools.event_team_bank import catalogue_bank, load_bank
    from tools.phase_five import validate_prefix
    from tools.phase_four import compare, trajectory_table
    from tools.phase_six_runner import Compiler

    if CAPACITY != 32 or not PACKED_EVENTS or not RECORD_EVENTS:
        raise ValueError("Phase 6A requires packed 32-slot events")
    device = jax.devices()[0]
    if options.backend == "gpu" and device.platform != "gpu":
        raise ValueError("The GPU screen requires a CUDA JAX device")
    bank_data = (options.bank / "manifest.json").read_bytes()
    if (options.reference / "bank.json").read_bytes() != bank_data:
        raise ValueError("Team bank differs from the Phase 4 trajectory reference")
    bank_meta = json.loads(bank_data)
    bank = load_bank(options.bank)
    if os.environ.get("NINJAX_COMPACT_STAT_EFFECTS") == "1":
        check_compact_bank(bank)
        # Rebuild pickled PyTrees so Move's schema normalization runs after
        # bounds validation, before any battle state is allocated.
        bank = (jax.tree.map(lambda x: x, bank[0]), jax.tree.map(lambda x: x, bank[1]), *bank[2:])
        move = bank[1]
        if any(np.dtype(field.dtype) != np.dtype("int8") for field in
               (move.boost_stat, move.boost_stages, move.self_stat, move.self_stages,
                move.secondaries.stats, move.secondaries.stages,
                move.secondaries.user_stats, move.secondaries.user_stages)):
            raise ValueError("Compact move bank did not normalize to int8")
    if os.environ.get("NINJAX_SHARED_MOVE_CATALOGUE") == "1":
        bank = catalogue_bank(bank)
        manifest["catalogue_fingerprint"] = bank[1].catalogue.fingerprint
    expected = trajectory_table(options.reference, GAMES)
    steady_expected = expected
    if options.steady_reference is not None:
        if (options.steady_reference / "bank.json").read_bytes() != bank_data:
            raise ValueError("Team bank differs from the extended steady reference")
        if options.steady_games > bank_meta["games"]:
            raise ValueError("The team bank cannot cover the extended steady suite")
        steady_expected = trajectory_table(options.steady_reference, options.steady_games)
        if compare(expected, steady_expected[:GAMES]) != (0, 0):
            raise ValueError("Extended steady reference disagrees with the complete suite")
    options.output.mkdir(parents=True, exist_ok=False)
    manifest.update(compaction={name: os.environ.get(name, "0") for name in COMPACTION_FLAGS},
                    source=source_state(options.output), bank=bank_meta, device_kind=device.device_kind,
                    platform_version=device.client.platform_version, jax_version=jax.__version__,
                    jaxlib_version=version("jaxlib"),
                    cpu_affinity=sorted(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else None,
                    cache_enabled=bool(jax.config.jax_enable_compilation_cache),
                    cache_dir=jax.config.jax_compilation_cache_dir, setup_seconds=perf_counter() - started)
    save_json(options.output / "manifest.json", manifest)
    compiler = Compiler()
    session = Session(options, jax, compiler)
    cases = configurations(options)
    screen = Screen(options, session, cases) if options.mode == "screen" else None
    trial_cases = [("A0", 0)] if screen else cases
    jobs = [(config, window, games, screen) for window, games in validation_windows(options)
            for config in trial_cases]
    trials = []
    try:
        for config, window, games, observer in jobs:
            session.case = config
            session.validating = observer is None
            directory = options.output / ("capture-control" if observer else label(config))
            if observer is None and (options.both_windows or options.advance):
                directory = options.output / ("steady" if window else "complete") / label(config)
            directory.mkdir(parents=True)
            (directory / "bank.json").write_bytes(bank_data)
            rollout = SimpleNamespace(output=directory, width=options.width, games=games,
                                      target=10_000_000, refill_chunk=options.refill_chunk,
                                      steady_batches=window, measure_batch_latency=True)
            collect_refill(rollout, bank, games, bank_meta["seed"],
                           runner_factory=session.factory, observe_input=observer,
                           observe_batches=set(options.capture))
            validation_start = perf_counter()
            summary = json.loads((directory / "summary.json").read_text())
            if window:
                decisions = validate_prefix(directory / "refill-trace.npz", steady_expected)
                if decisions != window * options.width or summary["active_fraction"] != 1:
                    raise ValueError("Steady-state window was underfilled")
            else:
                actual = trajectory_table(directory, games)
                if compare(expected[:games], actual) != (0, 0):
                    raise ValueError(f"{label(config)} trajectory differs from reference")
                decisions = int(np.count_nonzero(actual))
            if (decisions != summary["pooled"]["decisions"] or not summary["complete"]
                    or summary["parity_leaves"] != session.output_tree.num_leaves):
                raise ValueError("Rollout did not validate every accepted decision")
            summary["trajectory_validation_seconds"] = perf_counter() - validation_start
            trials.append({"case": label(config), "trajectory_parity_decisions": decisions, **summary})
            save_json(options.output / "validated-rollouts.json", trials)
            if observer and options.advance:
                if set(options.capture) != screen.seen:
                    raise ValueError("Missing requested captures before finalist selection")
                selected = finalists(screen.rows, cases)
                save_json(options.output / "finalists.json", [label(case) for case in selected])
                jobs.extend((case, length, options.games, None) for length in (160, None) for case in selected)
        if screen and (missing := set(options.capture) - screen.seen):
            raise ValueError(f"Rollout ended before requested snapshot batches {sorted(missing)}")
    finally:
        compiler.close()
        save_json(options.output / "session.json", {
            "total_wall_seconds": perf_counter() - started,
            "parity_cache": parity_cache_stats(),
            "control_stage_build_seconds": session.compile_seconds,
            "control_cache_events": session.baseline_cache_events,
            "cache_events": dict(compiler.events), "variant_stages": compiler.report,
            "rollout_warmup_seconds": session.warmup, "rollouts": trials,
            "peak_host_rss_mib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024})
    rows = screen.rows if screen else [{key: row[key] for key in
            ("case", "trajectory_parity_decisions", "active_fraction", "timed_seconds",
             "accepted_decisions_per_second", "median_batch_ms", "p95_batch_ms", "replayed")}
            for row in trials]
    with (options.output / "comparison.csv").open("w", newline="") as stream:
        columns = [name for name in rows[0] if name != "sample_seconds"]
        writer = csv.DictWriter(stream, fieldnames=columns, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def main():
    """Print the manifest by default and execute only when requested."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--bank", type=Path, default=ROOT / ".profiling/event-study/bank")
    parser.add_argument("--reference", type=Path, default=ROOT / ".profiling/phase-four/reference")
    parser.add_argument("--cache", type=Path, default=ROOT / ".profiling/jax-cache")
    parser.add_argument("--backend", choices=("cpu", "gpu"), default="gpu")
    parser.add_argument("--mode", choices=("screen", "validate"), default="screen")
    parser.add_argument("--width", type=int, default=24_576)
    parser.add_argument("--status-capacity", type=int, default=0,
                        help="Eligible status bucket with exact fallback (0 retains historical full width)")
    parser.add_argument("--games", type=int, default=GAMES)
    parser.add_argument("--refill-chunk", type=int, default=256)
    parser.add_argument("--cpu-count", type=int, default=2, help="use the Phase 5 host affinity by default")
    parser.add_argument("--samples", type=int, default=7)
    parser.add_argument("--compact", nargs="+", type=int, default=[256, 1024, 4096])
    parser.add_argument("--capture", nargs="+", type=int, default=list(DEFAULT_CAPTURE))
    parser.add_argument("--case", choices=IMPLEMENTED + FOLLOWUP, action="append")
    parser.add_argument("--candidate-only", action="store_true",
                        help="Validate explicit candidates without an additional A0 rollout")
    parser.add_argument("--followup", action="store_true", help="use the Phase 6A.2 screen matrix")
    parser.add_argument("--advance", action="store_true",
                        help="Validate A0, A2-1024 and a faster follow-up after screening")
    parser.add_argument("--both-windows", action="store_true",
                        help="Share executables across steady and full validation")
    parser.add_argument("--profile-batch", type=int)
    parser.add_argument("--profile-label", action="append")
    parser.add_argument("--a5-base", choices=("A2", "A3"), default="A2",
                        help="combine A4 with the selected mixed-batch specialization")
    parser.add_argument("--steady-batches", type=int, help="Stop after this many fully occupied calls")
    parser.add_argument("--steady-games", type=int, help="Game coverage of the extended steady reference")
    parser.add_argument("--steady-reference", type=Path, help="Trajectory directory for an extended steady suite")
    parser.add_argument("--save-snapshots", action="store_true")
    parser.add_argument("--parity-lanes", type=int, default=0,
                        help="save evenly spaced pre-step lanes for cross-schema replay")
    parser.add_argument("--diagnostics", action="store_true")
    parser.add_argument("--secondary-inputs", type=int, default=0,
                        help="capture up to this many first-hit secondary inputs per pass")
    parser.add_argument("--profile", action="store_true")
    parser.add_argument("--execute", action="store_true")
    options = parser.parse_args()
    if not 0 <= options.status_capacity <= options.width:
        parser.error("--status-capacity must be between zero and the batch width")
    if options.candidate_only and (options.mode != "validate" or not options.case or "A0" in options.case):
        parser.error("--candidate-only requires validate mode and explicit non-A0 cases")
    if options.followup and options.case:
        parser.error("--followup defines its own cases")
    labels = {label(case) for case in configurations(options)}
    if options.advance and (options.mode != "screen" or 80 not in options.capture
                            or "A2-1024" not in labels or options.steady_batches):
        parser.error("--advance requires full screening with batch 80 and A2-1024")
    if options.both_windows and options.mode != "validate":
        parser.error("--both-windows requires validate mode")
    if options.steady_reference is not None or options.steady_games is not None:
        if (not options.both_windows or options.steady_reference is None
                or options.steady_games is None or options.steady_games < GAMES):
            parser.error("An extended reference requires --both-windows, --steady-reference and --steady-games >= 98304")
    if options.profile_label or options.profile_batch is not None:
        if not options.profile or options.mode != "screen":
            parser.error("Profile selection requires --profile in screen mode")
        if set(options.profile_label or []) - labels:
            parser.error("Profile labels must be present in the selected cases")
        if options.profile_batch is not None and options.profile_batch not in options.capture:
            parser.error("Profile batch must be a captured batch")
    if not 1 <= options.width <= options.games <= GAMES or min(options.samples, options.refill_chunk,
                                                                *options.compact) <= 0:
        parser.error("Require positive sizes and width <= games <= 98304")
    if min(options.capture) < 0 or min(options.cpu_count, options.secondary_inputs, options.parity_lanes) < 0 or (
            options.steady_batches is not None and options.steady_batches < 1):
        parser.error("Capture indices must be nonnegative and the steady window positive")
    if options.parity_lanes and options.mode != "screen":
        parser.error("--parity-lanes requires screen mode")
    if options.mode == "screen" and options.steady_batches and max(options.capture) >= options.steady_batches:
        parser.error("Every capture must fit the steady window")
    environment = settings(options)
    manifest = {"options": {key: str(value) if isinstance(value, Path) else value
                            for key, value in vars(options).items()},
                "cases": [{"label": label(config), "capacity": config[1]} for config in configurations(options)],
                "windows": [{"steady_batches": window, "games": games}
                            for window, games in validation_windows(options)],
                "environment": environment,
                "compaction": {name: os.environ.get(name, "0") for name in COMPACTION_FLAGS},
                "host": platform.platform()}
    if options.execute:
        run(options, environment, manifest)
    else:
        print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
