"""Compare move or action finalization fusion with the combined GPU schedule."""
import argparse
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

from ninjax.enums.abilities import AbilityEnum
from ninjax.enums.pokemon import StatEnum, Type
from ninjax.moves.execution import _charge_selected_move
from ninjax.records.events import EventKind
from ninjax.side.property_effects import _pack_bank
from ninjax.side.updates import add_boosts, update_active_fields
from ninjax.teams.construction import make_move
from tools import benchmark_gate_matrix as matrix
from tools import benchmark_move_pipeline as moves
from tools import benchmark_staged_candidates as saved
from tools import benchmark_staged_optimizations as optim
from tools import benchmark_staged_step as bench
from tools.staged import staged_action_gate_candidates as actions
from tools.staged import staged_forced_switch_gate_candidate as hit

jax = bench.jax
FUSIONS = {
    "finalizers": ("forced", "finalize_hit", "finalize_move", "finalize_fused", hit.lower_fused_finalizers),
    "dispatch": ("checkpoint", "dispatch_other", "retire_action", "dispatch_retire", actions.lower_fused_dispatch),
}


def arguments():
    """Select one width-eight command-buffer mode and a fresh process phase."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("build", "replay"))
    parser.add_argument("--buffers", choices=("off", "on"), required=True)
    parser.add_argument("--fusion", choices=tuple(FUSIONS), default="finalizers")
    parser.add_argument("--profile", action="store_true")
    args = parser.parse_args()
    args.label = f"{args.buffers}-8"
    args.width = args.batch_size = 8
    args.workload, args.mapping, args.target = "mixed", "vmap", "step"
    args.previous = matrix.PREVIOUS / args.label
    args.archive = args.previous / "stages"
    args.output = matrix.RUN / args.label / "combined.json"
    args.saved_off = False
    args.candidate, args.queue = matrix.RETAINED, "tail"
    args.fixtures = matrix.FIXTURES
    return args


def build(args, report, path, metadata, gpu):
    """Compile the fused stage and check it against both saved executables."""
    candidate, first, second, _, lower = FUSIONS[args.fusion]
    # Use real width-eight operands, including both passes of the drag control.
    sample_args = argparse.Namespace(**vars(args))
    sample_args.mode = "screen"
    tree, cases = matrix.samples(sample_args, first, gpu)
    bench._report(report, path, "lowering")
    start = perf_counter()
    lowered = lower(cases["mixed.1"][0], tree)
    report["lower_seconds"] = perf_counter() - start
    report["hlo_bytes"] = len(lowered.as_text().encode())
    bench.clean_frontend()
    bench._report(report, path, "lowered")
    start = perf_counter()
    fused = lowered.compile()
    report["compile_seconds"] = perf_counter() - start
    del lowered
    bench.clean_frontend()
    bench._report(report, path, "compiled")
    _, first_stage = matrix.replacement(args, candidate, metadata, gpu)
    second_stage = matrix.stage_control(args, second, gpu, tree)
    for label, (values, _) in cases.items():
        expected = bench.to_host(second_stage(*first_stage(*values)))
        report["parity"][label] = moves.check_leaves(fused(*values), expected)
        bench._report(report, path, f"{label}_parity")
    saved.write_pickle(path.with_name("fused.pickle"),
                       (metadata, bench.serialize_executable.serialize(fused)))


def with_fusion(schedule, fused, fusion):
    """Replace the selected adjacent stages and preserve the rest of the schedule."""
    _, first, second, name, _ = FUSIONS[fusion]
    entry, queued, ending = schedule
    index = next(i for i, (stage, _) in enumerate(queued) if stage == first)
    if queued[index + 1][0] != second:
        raise ValueError(f"{first} and {second} must be adjacent")
    return entry, (*queued[:index], (name, fused), *queued[index + 2:]), ending


def rollback_batch(args, cpu, gpu):
    """Build directed move cases that exercise finalizer rollback and continuation."""
    with jax.default_device(cpu):
        _, base = bench._cases(args)
        episode, action = base[0]
        neutral = bench.jnp.int32([Type.NORMAL, Type.NONE])
        battle = update_active_fields(episode.battle, 1, ability=bench.jnp.int32([AbilityEnum.NONE]),
                                      type_list=neutral, base_types=neutral, item=bench.jnp.int32([0]))
        episode = optim.equip_move(episode.replace(battle=battle), 1, "Calm Mind")
        copycat = optim.equip_move(episode, 0, "Copycat")
        called = copycat.replace(
            battle=copycat.battle.replace(last_executed_move=_pack_bank(make_move("Tackle"))))
        charged = optim.equip_move(episode, 0, "Solar Beam")
        key, battle = _charge_selected_move(charged.key, charged.battle_with_writer(), player=0,
                                            identifier=make_move("Solar Beam").identifier[0])
        charged = charged.store_battle(battle).replace(key=key)
        continued = action.at[0].set(5)
        v = battle.volatile_status
        interrupted = charged.store_battle(
            battle.replace(volatile_status=v.replace(flinched=v.flinched.at[0, 0].set(True))))
        strike = optim.equip_move(episode, 0, "Tackle")
        slot = strike.battle.active_index[0, 0]
        team = strike.battle.team
        miss = strike.replace(battle=strike.battle.replace(team=team.replace(
            moves=team.moves.replace(accuracy=team.moves.accuracy.at[0, slot, 0].set(0)))))
        cases = [(copycat, action), (called, action), (charged, continued), (interrupted, continued),
                 (optim.equip_move(episode, 0, "Future Sight"), action), (miss, action),
                 (optim.equip_move(strike, 1, "Protect"), action), (strike, action)]
        return jax.device_put(bench.stack(cases), gpu)


def instruct_batch(args, cpu, gpu):
    """Create an Instruct follow-up that spends the target's final PP."""
    with jax.default_device(cpu):
        _, base = bench._cases(args)
        episode, action = base[0]
        episode = optim.equip_move(optim.equip_move(episode, 0, "Instruct"), 1, "Tackle")
        battle = add_boosts(episode.battle_with_writer(), 0, StatEnum.SPEED, 6)
        slot = battle.active_index[1, 0]
        team = battle.team
        bank = team.moves.replace(current_pp=team.moves.current_pp.at[1, slot, 0, 0].set(1))
        volatile = battle.volatile_status
        history = volatile.move_history.replace(last_move_id=volatile.move_history.last_move_id.at[1, 0].set(33))
        episode = episode.store_battle(battle.replace(
            team=team.replace(moves=bank), volatile_status=volatile.replace(move_history=history)))
        return jax.device_put(bench.repeat_lanes(bench.stack([(episode, action)]), args.width, 1), gpu)


def check_instruct(result, output_tree, width):
    """Require the expected move event order in every directed Instruct lane."""
    tree = output_tree.children()[0]
    episode = jax.tree.unflatten(tree, result[:tree.num_leaves])
    events = bench.to_host(jax.vmap(type(episode.event_history).unpack)(episode.event_history))
    move_ids = [events.detail[index][events.valid[index] & (events.kind[index] == EventKind.MOVE)].tolist()
                for index in range(width)]
    if any(ids != [689, 33] for ids in move_ids):
        raise AssertionError(f"Unexpected Instruct event sequence: {move_ids}")
    return move_ids


def replay(args, report, path, metadata, gpu, cpu):
    """Alternate the combined and fused schedules on identical battle inputs."""
    batches, carry_tree, setup_tree, _ = matrix.make_fixtures(args, cpu, gpu)
    if args.fusion == "finalizers":
        batches["rollback"] = rollback_batch(args, cpu, gpu)
    else:
        batches["instruct"] = instruct_batch(args, cpu, gpu)
    bench.clean_frontend()
    bench._report(report, path, "fixtures_ready")
    original, previous, output_tree = matrix.previous_schedules(args, gpu, metadata)
    del original
    bench.clean_frontend()
    control = matrix.combined_schedule(args, previous, metadata, gpu)
    del previous
    executable = saved.wrapped_archive(path.with_name("fused.pickle"), gpu, metadata)
    fused = with_fusion(control, executable, args.fusion)
    schedules = {"combined": control, "fused": fused}
    continuation = jax.jit(partial(optim.any_eligible, carry_tree))
    bench.clean_frontend()
    bench._report(report, path, "schedules_loaded")
    warm_args = argparse.Namespace(**(vars(args) | {"output": path}))
    for index, (label, batch) in enumerate(batches.items()):
        values = tuple(jax.tree.leaves(batch))
        calls = {name: matrix.invoke_variant(args, "combined", values, schedule, setup_tree, continuation)
                 for name, schedule in schedules.items()}
        warm_calls = ({name: matrix.warm_variant(warm_args, report, "combined", values, schedule,
                                                setup_tree, continuation)
                       for name, schedule in schedules.items()} if index == 0 else calls)
        result = warm_calls["combined"]()
        expected = bench.to_host(result)
        row = report["cases"][label] = {"accepted": int(expected[-1].sum())}
        if label == "rollback" and row["accepted"] != args.width:
            raise AssertionError("Every directed rollback action must be accepted")
        if label == "drag":
            matrix.check_drag(args, row, batch[0], result, output_tree)
        if label == "instruct":
            row["move_ids"] = check_instruct(result, output_tree, args.width)
        row["parity"] = moves.check_leaves(warm_calls["fused"](), expected)
        if index == 0:
            bench.clean_frontend()
            for call in calls.values():
                jax.block_until_ready(call())
        bench._report(report, path, f"{label}_parity")
        if label in ("rollback", "instruct"):
            continue
        optim.paired_timing(calls, 7, row, path, report=report)
        matrix.normalize_throughput(row)
        if args.profile and (label == "mixed" or (args.fusion == "dispatch" and label == "no_moves")):
            moves.profile_calls(calls, label)
        bench._report(report, path, f"{label}_timed")


def main():
    """Keep candidate builds and replays within the existing memory guard."""
    args = arguments()
    directory = "finalizer-fusion" if args.fusion == "finalizers" else "dispatch-fusion"
    path = Path(".profiling") / directory / args.label / f"{args.mode}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
    jax.config.update("jax_enable_compilation_cache", False)
    flags = os.environ.get("XLA_FLAGS", "")
    if ("--xla_gpu_enable_command_buffer=" in flags.split()) != (args.buffers == "off"):
        raise ValueError("The requested command-buffer mode does not match XLA_FLAGS")
    report = {"mode": args.mode, "fusion": args.fusion, "width": args.width, "buffers": args.buffers,
              "xla_flags": flags, "cache_enabled": False, "rss_limit_mib": 7000,
              "parity": {}, "cases": {}, "cpu_affinity": sorted(os.sched_getaffinity(0))}
    bench._report(report, path, "starting")
    Thread(target=bench._watch_rss, args=(7000, report, path), daemon=True).start()
    Thread(target=bench.watch_stage_progress, args=(report, path), daemon=True).start()
    gpu, cpu = jax.devices("gpu")[0], jax.devices("cpu")[0]
    metadata = bench.archive_metadata(gpu, args)
    with jax.default_device(gpu):
        if args.mode == "build":
            build(args, report, path, metadata, gpu)
        else:
            replay(args, report, path, metadata, gpu, cpu)
    bench._report(report, path, "complete")


if __name__ == "__main__":
    main()
