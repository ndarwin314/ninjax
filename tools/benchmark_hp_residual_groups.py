"""Screen and replay the after-cures HP gate in the width-eight combined schedule."""
import argparse
from contextlib import nullcontext
from functools import partial
import os
from pathlib import Path
import resource
import sys
from threading import Thread
from time import perf_counter

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
if os.environ.get("NINJAX_ROCM_SITE"):
    sys.path.append(os.environ["NINJAX_ROCM_SITE"])

import jax
import jax.numpy as jnp

from ninjax.enums.abilities import AbilityEnum
from ninjax.enums.pokemon import Status
from ninjax.side.updates import update_active_fields
from tools import benchmark_gate_matrix as matrix
from tools import benchmark_move_pipeline as moves
from tools import benchmark_staged_candidates as saved
from tools import benchmark_staged_optimizations as optim
from tools import benchmark_staged_step as bench
from tools.staged import staged_field_gate_candidate as field_gate
from tools.staged import staged_hp_residual_candidate as candidate


def arguments():
    """Choose one native width-eight ROCm mode."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--buffers", choices=("off", "on"), required=True)
    parser.add_argument("--mode", choices=("screen", "replay"), default="screen")
    parser.add_argument("--profile", action="store_true")
    args = parser.parse_args()
    args.label = f"{args.buffers}-8"
    args.width = args.batch_size = 8
    args.workload, args.mapping, args.target = "mixed", "vmap", "step"
    args.saved_off = False
    args.previous = matrix.PREVIOUS / args.label
    args.archive = args.previous / "stages"
    args.candidate, args.queue = matrix.RETAINED, "tail"
    args.fixtures = matrix.FIXTURES
    args.output = matrix.RUN / args.label / "combined.json"
    return args


def directed_inputs(values, tree, cpu, gpu):
    """Create an empty batch and an active batch with ordered damage and healing."""
    data = jax.tree.unflatten(tree, values)
    index = int(jnp.argmax(field_gate.field_eligible(data)))
    with jax.default_device(cpu):
        episode, replacement, valid, accepted = jax.tree.map(lambda x: x[index], jax.device_put(data, cpu))
        state = update_active_fields(episode.battle_with_writer(), 0, status=jnp.int32([Status.NONE]))
        state = update_active_fields(state, 1, status=jnp.int32([Status.NONE]))
        volatile = state.volatile_status
        residual = volatile.residuals
        state = state.replace(volatile_status=volatile.replace(residuals=residual.replace(
            aqua_ring=jnp.zeros_like(residual.aqua_ring), ingrain=jnp.zeros_like(residual.ingrain),
            leech_seed=jnp.zeros_like(residual.leech_seed), curse=jnp.zeros_like(residual.curse))))
        clear = episode.store_battle(state)
        burned = clear.store_battle(update_active_fields(state, 0, status=jnp.int32([Status.BURN])))
        toxic = update_active_fields(state, 0, status=jnp.int32([Status.TOXIC]))
        toxic = clear.store_battle(toxic.replace(toxic_counter=toxic.toxic_counter.at[0, 0].set(2)))
        # Leech Seed can faint the victim, and Liquid Ooze can then faint the recipient.
        seed = update_active_fields(state, 0, ability=jnp.int32([AbilityEnum.LIQUID_OOZE]), current_hp=jnp.int32([1]))
        seed = update_active_fields(seed, 1, ability=jnp.int32([AbilityEnum.NONE]), current_hp=jnp.int32([1]))
        v = seed.volatile_status
        seed = clear.store_battle(seed.replace(volatile_status=v.replace(
            residuals=v.residuals.replace(leech_seed=v.residuals.leech_seed.at[0, 0].set(-1)))))
        root = update_active_fields(state, 0, current_hp=jnp.int32([1]))
        v = root.volatile_status
        root = clear.store_battle(root.replace(volatile_status=v.replace(residuals=v.residuals.replace(
            aqua_ring=v.residuals.aqua_ring.at[0, 0].set(-1), ingrain=v.residuals.ingrain.at[0, 0].set(-1)))))
        curse = update_active_fields(state, 0, current_hp=jnp.int32([1]))
        v = curse.volatile_status
        curse = clear.store_battle(curse.replace(volatile_status=v.replace(
            residuals=v.residuals.replace(curse=v.residuals.curse.at[0, 0].set(-1)))))
        lanes = (clear, burned, toxic, seed, root, curse, clear, clear)
        return {
            name: tuple(jax.tree.leaves(jax.device_put(
                bench.stack([(lane, replacement, valid, accepted) for lane in sources]), gpu)))
            for name, sources in (("empty", (clear,) * 8), ("active", lanes), ("one_active", (burned,) + (clear,) * 7))
        }


def call(execute, values, *, annotate=None):
    """Submit one finish call with an optional native stage marker."""
    with annotate("ninjax.stage.finish") if annotate else nullcontext():
        return execute(*values)


def screen(args, report, path, metadata, gpu, cpu):
    """Compile the gate and alternate stage timings on matched snapshots."""
    tree, snapshots = matrix.samples(args, "finish", gpu)
    cases = {name: values for name, (values, _) in snapshots.items()}
    base = cases["mixed.1"]
    cases.update(directed_inputs(base, tree, cpu, gpu))
    cases["countdown"] = saved.delayed_controls(base, tree, due=False)
    cases["due"] = saved.delayed_controls(base, tree, due=True)
    bench._report(report, path, "lowering")
    start = perf_counter()
    lowered = candidate.lower_candidate(base, tree)
    report["lower_seconds"] = perf_counter() - start
    report["hlo_bytes"] = len(lowered.as_text().encode())
    bench.clean_frontend()
    bench._report(report, path, "lowered")
    start = perf_counter()
    execute = lowered.compile()
    report["compile_seconds"] = perf_counter() - start
    del lowered
    bench.clean_frontend()
    bench._report(report, path, "compiled")
    _, control = matrix.replacement(args, "field_delayed", metadata, gpu)
    for label, values in cases.items():
        row = report["cases"][label] = {}
        calls = {"control": partial(call, control, values), "hp_gate": partial(call, execute, values)}
        expected = bench.to_host(calls["control"]())
        row["parity"] = moves.check_leaves(calls["hp_gate"](), expected)
        bench._report(report, path, f"{label}_parity")
        optim.paired_timing(calls, 7, row, path, report=report)
        if args.profile and label in ("mixed.1", "empty", "active", "due", "replacement.1"):
            moves.profile_calls(calls, label)
        bench._report(report, path, f"{label}_timed")
    saved.write_pickle(path.with_name("hp-gate.pickle"),
                       (metadata, bench.serialize_executable.serialize(execute)))


def replay(args, report, path, metadata, gpu, cpu):
    """Replace only the finish executable and check every public output leaf."""
    batches, carry_tree, setup_tree, _ = matrix.make_fixtures(args, cpu, gpu)
    bench.clean_frontend()
    bench._report(report, path, "fixtures_ready")
    original, previous, output_tree = matrix.previous_schedules(args, gpu, metadata)
    del original
    bench.clean_frontend()
    control = matrix.combined_schedule(args, previous, metadata, gpu)
    del previous
    execute = saved.wrapped_archive(path.with_name("hp-gate.pickle"), gpu, metadata)
    schedules = {"control": control, "hp_gate": saved.substitute(control, {"finish": execute})}
    continuation = jax.jit(partial(optim.any_eligible, carry_tree))
    bench.clean_frontend()
    bench._report(report, path, "schedules_loaded")
    warm_args = argparse.Namespace(**(vars(args) | {"output": path}))
    for index, (label, batch) in enumerate(batches.items()):
        values = tuple(jax.tree.leaves(batch))
        calls = {name: matrix.invoke_variant(args, "combined", values, schedule, setup_tree, continuation)
                 for name, schedule in schedules.items()}
        warm = ({name: matrix.warm_variant(warm_args, report, "combined", values,
                                          schedule, setup_tree, continuation)
                 for name, schedule in schedules.items()} if index == 0 else calls)
        result = warm["control"]()
        expected = bench.to_host(result)
        row = report["cases"][label] = {"accepted": int(expected[-1].sum())}
        if label == "drag":
            matrix.check_drag(args, row, batch[0], result, output_tree)
        row["parity"] = moves.check_leaves(warm["hp_gate"](), expected)
        if index == 0:
            bench.clean_frontend()
            for execute in calls.values():
                jax.block_until_ready(execute())
        bench._report(report, path, f"{label}_parity")
        optim.paired_timing(calls, 7, row, path, report=report)
        matrix.normalize_throughput(row)
        if args.profile and label in ("mixed", "no_moves"):
            moves.profile_calls(calls, label)
        bench._report(report, path, f"{label}_timed")


def main():
    """Screen in a fresh cache-disabled process under the replay memory guard."""
    args = arguments()
    path = Path(".profiling/hp-residual-groups") / args.label / f"{args.mode}.json"
    resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
    jax.config.update("jax_enable_compilation_cache", False)
    flags = os.environ.get("XLA_FLAGS", "")
    if ("--xla_gpu_enable_command_buffer=" in flags.split()) != (args.buffers == "off"):
        raise ValueError("The requested command-buffer mode does not match XLA_FLAGS")
    report = {"mode": args.mode, "width": 8, "buffers": args.buffers, "xla_flags": flags, "cache_enabled": False,
              "rss_limit_mib": 7000, "cpu_affinity": sorted(os.sched_getaffinity(0)), "cases": {}}
    bench._report(report, path, "starting")
    Thread(target=bench._watch_rss, args=(7000, report, path), daemon=True).start()
    Thread(target=bench.watch_stage_progress, args=(report, path), daemon=True).start()
    gpu, cpu = jax.devices("gpu")[0], jax.devices("cpu")[0]
    metadata = bench.archive_metadata(gpu, args)
    with jax.default_device(gpu):
        measure = screen if args.mode == "screen" else replay
        measure(args, report, path, metadata, gpu, cpu)
    bench._report(report, path, "complete")


if __name__ == "__main__":
    main()
