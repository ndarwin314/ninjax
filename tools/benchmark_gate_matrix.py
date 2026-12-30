"""Screen batch gates independently, then replay a selected combination."""
import argparse
from functools import partial
from importlib import import_module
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
from ninjax.enums.pokemon import Type
from ninjax.side.updates import update_active_fields
from tools import benchmark_move_pipeline as moves
from tools import benchmark_staged_candidates as saved
from tools import benchmark_staged_optimizations as optim
from tools import benchmark_staged_step as bench
from tools.staged import staged_compact_candidates as compact
from tools.staged import staged_queue_gates as queue
from tools.staged import staged_route_experiments as routes

jax = bench.jax
jnp = bench.jnp
PREVIOUS = Path(".profiling/staged-move-pipeline")
RUN = Path(".profiling/staged-gate-matrix")
FIXTURES = ("mixed", "status", "no_moves", "one_move", "scheduler",
            "all_status", "replacement", "recharge", "drag", "normal", "idle")
SPEC = {
    "prepare": ("prepare", "staged_prepare_gate_candidate", "prepare"),
    "setup_mask": ("setup_action", "staged_setup_mask_candidate", "setup_action"),
    "setup_idle": ("setup_action", "staged_setup_mask_candidate", "setup_idle"),
    "damage": ("damage", "staged_route_experiments", "damage"),
    "secondary": ("damage", "staged_secondary_candidates", "compact_damage_secondary"),
    "forced": ("finalize_hit", "staged_forced_switch_gate_candidate", "finalize_hit"),
    "actions": ("dispatch_other", "staged_action_gate_candidates", "actions"),
    "checkpoint": ("dispatch_other", "staged_action_gate_candidates", "checkpoint"),
    "field": ("finish", "staged_field_gate_candidate", "finish"),
    "delayed": ("finish", "staged_rare_gates", "finish"),
    "field_delayed": ("finish", "staged_field_gate_candidate", "finish_delayed"),
}
RETAINED = ("setup_idle", "prepare", "damage", "forced", "checkpoint", "field_delayed")


def arguments():
    """Choose the snapshot, candidate or full-replay phase."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("capture", "screen", "compare", "build", "combined"))
    parser.add_argument("--width", type=int, required=True)
    parser.add_argument("--rss-limit-mib", type=int, default=7000,
                        help="Host memory guard, or zero to disable")
    parser.add_argument("--buffers", choices=("on", "off"), required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--rounds", type=int, default=7)
    parser.add_argument("--fixtures", nargs="+", choices=FIXTURES, default=FIXTURES)
    parser.add_argument("--candidate", nargs="+", choices=tuple(SPEC), default=[])
    parser.add_argument("--queue", choices=("previous", "tail", "early"))
    parser.add_argument("--profile", action="store_true")
    parser.add_argument("--only", choices=("original", "previous", "combined"))
    args = parser.parse_args()
    if args.width <= 0 or args.rss_limit_mib < 0:
        parser.error("Width must be positive and RSS limit must be nonnegative")
    if args.mode == "combined" and not args.candidate:
        args.candidate = list(RETAINED)
    if args.queue is None:
        args.queue = "tail" if args.mode == "combined" else "previous"
    args.batch_size, args.mapping, args.workload, args.target = args.width, "vmap", "mixed", "step"
    args.label = f"{args.buffers}-{args.width}"
    args.saved_off = args.label == "off-4"
    args.previous = PREVIOUS / args.label
    if args.width == 4 and not (args.previous / "stages/manifest.pickle").exists():
        args.archive = Path(".profiling/staged-optimizations/off-stages" if args.saved_off
                            else ".profiling/staged-runtime/vmap-stages")
    else:
        args.saved_off = False
        args.archive = args.previous / "stages"
    if args.only and args.mode != "combined":
        parser.error("Use --only for a standalone full replay")
    return args


def _validated_leaves(data, *, env, trees):
    """Extract the prepare ABI without reconstructing abstract battle leaves."""
    leaves, tree = jax.tree.flatten(bench.validate(data, env=env))
    trees.append(tree)
    return tuple(leaves)


def drag_controls(episode, action):
    """Cover status and landed damaging drag, including active ability blocks."""
    sources = []
    for move, ability in (("Whirlwind", AbilityEnum.NONE), ("Dragon Tail", AbilityEnum.NONE),
                          ("Whirlwind", AbilityEnum.WIND_RIDER), ("Dragon Tail", AbilityEnum.SUCTION_CUPS)):
        state = optim.equip_move(optim.equip_move(episode, 1, "Calm Mind"), 0, move)
        neutral = jnp.int32([Type.NORMAL, Type.NONE])
        battle = update_active_fields(state.battle, 1, ability=jnp.int32([ability]),
                                      type_list=neutral, base_types=neutral, item=jnp.int32([0]))
        if move == "Dragon Tail":
            slot = battle.active_index[0, 0]
            bank = battle.team.moves
            bank = bank.replace(accuracy=bank.accuracy.at[0, slot, 0].set(1.0))
            battle = battle.replace(team=battle.team.replace(moves=bank))
        sources.append((state.replace(battle=battle), action))
    return sources


def make_fixtures(args, cpu, gpu):
    """Keep the previous fixtures and add controls for dispatched rare work."""
    original_args = argparse.Namespace(**vars(args))
    original_args.fixtures = [name for name in args.fixtures if name in FIXTURES[:5]]
    batches, carry_tree, setup_tree = moves.create_fixtures(original_args, cpu, gpu)
    with jax.default_device(cpu):
        _, base = bench._cases(args)
        env = bench.Battle()
        episode, action = base[0]
        volatiles = episode.battle.volatile_status
        recharge = volatiles.continuation.replace(recharging=jnp.ones_like(volatiles.continuation.recharging))
        recharge_state = episode.replace(battle=episode.battle.replace(volatile_status=volatiles.replace(continuation=recharge)))
        invalid = action.at[0].set(14)
        replace, replacement = base[3]
        finished = replace.replace(cursor=jnp.int32(2), field_pending=jnp.bool_(False))
        sources = {
            "all_status": [optim.status_active_fixtures(base)[0]],
            "replacement": [(finished, replacement)],
            "recharge": [(recharge_state, jnp.full_like(action, 5))],
            "drag": drag_controls(episode, action),
            "normal": base[:3],
            "idle": [(episode, invalid), (episode.replace(phase=jnp.int32(bench.Phase.TERMINAL)), action)],
        }
        for label in args.fixtures:
            if label not in sources:
                continue
            fixtures = sources[label]
            batch = bench.repeat_lanes(bench.stack(fixtures), args.width, len(fixtures))
            episode, choices = batch
            keys = jax.vmap(jax.random.fold_in)(episode.key, jnp.arange(args.width, dtype=jnp.uint32))
            batches[label] = jax.device_put((episode.replace(key=keys), choices), gpu)
        trees = []
        jax.eval_shape(partial(_validated_leaves, env=env, trees=trees), base[0])
    return batches, carry_tree, setup_tree, trees[0]


def previous_schedules(args, gpu, metadata):
    """Load the original control and the previous attempt-fusion schedule."""
    base, result_tree = moves.open_control(args, gpu, metadata)
    archive = argparse.Namespace(output=args.previous / "replay.json", variants=("merge",))
    schedules = moves.substitutions(archive, base, metadata, gpu)
    return schedules["control"], schedules["merge"], result_tree


def layout_manifest(args):
    """Use the native stage layout, with the historical fallback for old archives."""
    manifest = args.archive / "manifest.pickle"
    if manifest.exists():
        layout = saved.read_pickle(manifest)
        if len(layout) == 5:
            return layout
    return saved.read_pickle(PREVIOUS / "off-8/stages/manifest.pickle")


def stage_trees(args, prepare, carry, setup):
    """Map candidate stage names to their existing flattened input tree."""
    (*_, adapters) = layout_manifest(args)
    route = adapters["damage"][1]
    return {"prepare": prepare, "damage": route, "finalize_hit": route,
            "dispatch_other": setup, "finish": carry}


def capture_one(values, schedule, continuation, *, keep):
    """Record exact stage boundaries and execute only the normal queued passes."""
    entry, queued, ending = schedule
    captures = {}
    current = values
    for name, execute in entry:
        if name in keep:
            old = current
        current = execute(*current)
        if name in keep:
            captures[name] = [(old, current)]
    for index in range(6):
        for name, execute in queued:
            if name in keep:
                old = current
            current = execute(*current)
            if name in keep:
                captures.setdefault(name, []).append((old, current))
        if index == 1 and not bool(jax.device_get(continuation(*current))):
            break
    for name, execute in ending:
        if name in keep:
            old = current
        current = execute(*current)
        if name in keep:
            captures[name] = [(old, current)]
    return captures, current


def package_stage(values, expected):
    """Keep typed keys in portable stage snapshots."""
    return optim.pack_device_leaves(values), bench.to_host(expected)


def capture(args, report, batches, control, previous, continuation, setup_tree, trees):
    """Capture known stage outputs and screen scheduler-only gates."""
    snapshots = {name: {} for name in trees}
    for label in args.fixtures:
        values = tuple(jax.tree.leaves(batches[label]))
        captures, reference = capture_one(values, previous, continuation, keep=trees)
        calls = {name: partial(queue.invoke, values, previous, setup_tree, continuation, variant=name)
                 for name in ("previous", "tail", "early")}
        row = report["cases"][label] = {}
        expected = bench.to_host(optim.invoke(values, control, continuation))
        row["accepted"] = int(expected[-1].sum())
        row["capture_parity"] = moves.check_leaves(reference, expected)
        row["parity"], row["audit"] = {}, {}
        for name, call in calls.items():
            row["audit"][name] = []
            row["parity"][name] = moves.check_leaves(call(audit=row["audit"][name]), expected)
        optim.paired_timing(calls, args.rounds, row, args.output, report=report)
        normalize_throughput(row)
        for name, examples in captures.items():
            for index, (inputs, output) in enumerate(examples, 1):
                snapshots[name][f"{label}.{index}"] = package_stage(inputs, output)
        bench._report(report, args.output, label + "_captured")
    for name, examples in snapshots.items():
        saved.write_pickle(args.output.parent / f"{name}-snapshots.pickle", (trees[name], examples))


def normalize_throughput(row):
    """Use the observed accepted decisions for each full-step fixture."""
    for timing in row["runtime"].values():
        timing["decisions_per_second"] *= row["accepted"] / 4


def resize(value, width):
    """Adjust test operands to an actual target shape for fresh compilation."""
    return value[bench.np.arange(width) % value.shape[0]]


def samples(args, stage, gpu):
    """Load native-width snapshots, or widen them only for compiling an adapter."""
    directory = RUN / args.label
    snapshot_stage = "prepare" if stage == "setup_action" else stage
    path = directory / f"{snapshot_stage}-snapshots.pickle"
    if not path.exists():
        path = RUN / "off-8" / path.name
    tree, stored = saved.read_pickle(path)
    if stage == "setup_action":
        # Prepare outputs are the setup inputs on the first queued pass.
        # They have the same episode key fields as the prepare inputs.
        episode_size = tree.children()[0].num_leaves
        tree, _ = saved.read_pickle(path.with_name("finish-snapshots.pickle"))
        stored = {
            label: (tuple((value, inputs[index][1] if index < episode_size else False)
                          for index, value in enumerate(expected)), ())
            for label, (inputs, expected) in stored.items()
        }
    if args.mode == "build":
        controls = {"prepare": ("normal.1", "replacement.1"),
                    "setup_action": ("idle.1",), "damage": ("all_status.1",),
                    "finalize_hit": ("drag.2",), "dispatch_other": ("recharge.1",),
                    "finish": ("replacement.1",)}
        labels = ("mixed.1", *controls[stage])
        stored = {label: stored[label] for label in labels if label in stored}
    output = {}
    for label, (inputs, expected) in stored.items():
        resized = tuple((resize(value, args.width), key) for value, key in inputs)
        output[label] = (optim.unpack_device_leaves(resized, gpu),
                         tuple(resize(value, args.width) for value in expected))
    return tree, output


def candidate_module(args, name):
    """Resolve the stage gate and its adapter by the owning module."""
    stage, module, variant = SPEC[name]
    if args.saved_off and name == "damage":
        module = "staged_damage_gate_candidate"
    if args.saved_off and name == "field":
        variant = "finish_delayed"
    if args.label == "on-4" and name == "forced":
        variant = "finalize_hit_full"
    return stage, import_module(f"tools.staged.{module}"), variant


def stage_control(args, stage, gpu, tree):
    """Load a single original stage with matching archive metadata."""
    manifest = saved.read_pickle(args.archive / "manifest.pickle")
    if len(manifest) != 5 or manifest[0] != bench.archive_metadata(gpu, args):
        raise ValueError("The stage archive requires the original device and benchmark configuration")
    package = saved.read_pickle(args.archive / f"{stage}.pickle")
    execute = saved.load_package(package, gpu)
    _, _, _, _, adapters = manifest
    if stage not in adapters:
        return execute
    kind, _ = adapters[stage]
    adapter = compact.candidate_adapter(stage, tree) if kind == "compact" else routes.route_adapter(stage, "gated_compact", tree)
    return partial(adapter, execute)


def setup_reference(tree, values, *, setup_tree, check_work):
    """Return flat setup leaves and an independently reduced move predicate."""
    result = jax.vmap(bench.setup_action)(jax.tree.unflatten(tree, values))
    flat = jax.tree.leaves(result)
    index = moves.move_gate.setup_branch_index(setup_tree)
    mask = jnp.any(flat[index] == 0)
    if check_work:
        mask = mask.astype(jnp.int32) + 2 * jnp.any(result[0][2]).astype(jnp.int32)
    return *flat, mask


def build_one(args, report, name, metadata, gpu):
    """Cold compile one candidate, require stage parity, then time if requested."""
    stage, module, variant = candidate_module(args, name)
    tree, cases = samples(args, stage, gpu)
    control = None
    if args.mode == "screen" and stage == "finish":
        control = stage_control(args, stage, gpu, tree)
        inputs, _ = cases["mixed.1"]
        for label, due in (("countdown", False), ("due", True)):
            values = saved.delayed_controls(inputs, tree, due=due)
            cases[label + ".1"] = (values, bench.to_host(control(*values)))
    example, _ = next(iter(cases.values()))
    bench._report(report, args.output, name + "_lowering")
    start = perf_counter()
    if name == "damage" and not args.saved_off:
        lowered, adapter, _ = routes.lower_route_candidate("damage", "gated_compact", example, tree)
    else:
        lowered, adapter = module.lower_candidate(variant, example, tree)
    row = report["stages"][name] = {"lower_seconds": perf_counter() - start, "hlo_bytes": len(lowered.as_text().encode())}
    bench.clean_frontend()
    bench._report(report, args.output, name + "_lowered")
    start = perf_counter()
    executor = lowered.compile()
    row["compile_seconds"] = perf_counter() - start
    del lowered
    bench.clean_frontend()
    bench._report(report, args.output, name + "_compiled")
    execute = partial(adapter, executor)
    if stage == "setup_action":
        _, _, _, setup_tree, _ = layout_manifest(args)
        reference_setup = jax.jit(partial(setup_reference, tree, setup_tree=setup_tree,
                                          check_work=name == "setup_idle"))
        row["parity"] = {label: moves.check_leaves(execute(*values), bench.to_host(reference_setup(values)))
                         for label, (values, _) in cases.items()}
    else:
        row["parity"] = {label: moves.check_leaves(execute(*values), expected)
                         for label, (values, expected) in cases.items()}
    saved.write_pickle(args.output.parent / f"{name}.pickle",
                       (metadata, tree, bench.serialize_executable.serialize(executor)))
    if args.mode == "screen":
        if control is None:
            control = stage_control(args, stage, gpu, tree)
        if stage == "setup_action":
            control = partial(setup_with_host_mask, control, setup_tree)
        row["cases"] = {}
        for label, (values, _) in cases.items():
            if not label.endswith((".1", ".2")):
                continue
            fixture = label.rsplit(".", 1)[0]
            if fixture not in args.fixtures and fixture not in ("countdown", "due"):
                continue
            result = row["cases"][label] = {}
            jax.block_until_ready(control(*values))
            timings = {"control": partial(control, *values), name: partial(execute, *values)}
            if stage == "setup_action":
                timings = {label: partial(read_setup_flag, call) for label, call in timings.items()}
            optim.paired_timing(timings, args.rounds, result, args.output, report=report)
    bench._report(report, args.output, name + "_complete")


def setup_with_host_mask(control, setup_tree, *values):
    """Model the previous two GPU submissions at the setup boundary."""
    flat = control(*values)
    index = moves.move_gate.setup_branch_index(setup_tree)
    return *flat, moves.move_gate._has_move(flat[index])


def read_setup_flag(call):
    """Time the predicate readback the host scheduler performs in both variants."""
    values = call()
    active = int(jax.device_get(values[-1]))
    return values[:-1], active


def replacement(args, name, metadata, gpu):
    """Use the screen-tested executable with its original ABI."""
    stage, module, variant = candidate_module(args, name)
    source = args.output.parent / f"{name}.pickle"
    saved_metadata, tree, package = saved.read_pickle(source)
    if saved_metadata != metadata:
        raise ValueError(f"Incompatible executable {source}")
    execute = saved.load_package(package, gpu)
    adapter = (routes.route_adapter("damage", "gated_compact", tree)
               if name == "damage" and not args.saved_off else module.candidate_adapter(variant, tree))
    return stage, partial(adapter, execute)


def compare_stage(args, report, metadata, gpu):
    """Pair already compiled alternatives at a single staged boundary."""
    if len(args.candidate) < 2:
        raise ValueError("Choose at least two compiled alternatives for comparison")
    variants = {name: replacement(args, name, metadata, gpu) for name in args.candidate}
    stages = {stage for stage, _ in variants.values()}
    if len(stages) != 1:
        raise ValueError("Alternatives must replace the same stage")
    stage = stages.pop()
    _, cases = samples(args, stage, gpu)
    for label, (values, expected) in cases.items():
        fixture, index = label.rsplit(".", 1)
        if fixture not in args.fixtures or index not in ("1", "2"):
            continue
        row = report["cases"][label] = {}
        calls = {name: partial(execute, *values) for name, (_, execute) in variants.items()}
        row["parity"] = {name: moves.check_leaves(call(), expected) for name, call in calls.items()}
        optim.paired_timing(calls, args.rounds, row, args.output, report=report)
        bench._report(report, args.output, label + "_timed")


def audit_drag(before, outcome, output_tree):
    """Record successful and ability-blocked drag behavior in actual replay lanes."""
    episode_tree = output_tree.children()[0]
    episode = jax.tree.unflatten(episode_tree, outcome[:episode_tree.num_leaves])
    prior, after, abilities = bench.to_host((before.battle.active_index[:, 1, 0],
                                            episode.battle.active_index[:, 1, 0],
                                            episode.battle.known_abilities[:, 1, 0]))
    return {"target_changed": (prior != after).tolist(), "target_ability_revealed": abilities.tolist()}


def check_drag(args, row, before, outcome, output_tree):
    """Confirm the live controls cover two successful and two blocked drags."""
    row["drag_control"] = audit_drag(before, outcome, output_tree)
    required = [lane % 4 < 2 for lane in range(args.width)]
    revealed = row["drag_control"]["target_ability_revealed"]
    blocked = {2: int(AbilityEnum.WIND_RIDER), 3: int(AbilityEnum.SUCTION_CUPS)}
    reveals_match = all(revealed[lane] == blocked[lane % 4]
                        for lane in range(args.width) if lane % 4 in blocked)
    if (row["accepted"] != args.width or row["drag_control"]["target_changed"] != required
            or not reveals_match):
        raise AssertionError(f"Drag controls did not exercise the intended switch outcomes: {row}")


def combined_schedule(args, previous, metadata, gpu):
    """Apply the selected stage gates to the previously enabled pair."""
    replacements = dict(replacement(args, name, metadata, gpu) for name in args.candidate)
    if len(replacements) != len(args.candidate):
        raise ValueError("Select one replacement per staged boundary")
    return saved.substitute(previous, replacements)


def invoke_variant(args, name, values, schedule, setup_tree, continuation):
    """Bind one of the three full-step replay entry points."""
    if name == "original":
        return partial(optim.invoke, values, schedule, continuation)
    retained = name == "combined"
    return partial(queue.invoke, values, schedule, setup_tree, continuation,
                   variant=args.queue if retained else "previous",
                   setup_mask=retained and any(name in args.candidate for name in ("setup_mask", "setup_idle")),
                   setup_idle=retained and "setup_idle" in args.candidate)


def warm_stage(execute, report, path, label, *values):
    """Keep cold initialization visible and outside warmed timing samples."""
    result = jax.block_until_ready(execute(*values))
    bench._report(report, path, label + "_warm")
    return result


def warm_variant(args, report, name, values, schedule, setup_tree, continuation):
    """Synchronize the first invocation at each stage for progress diagnostics."""
    instrumented = tuple(tuple((stage, partial(warm_stage, execute, report, args.output,
                                               f"{name}_{stage}"))
                               for stage, execute in group) for group in schedule)
    return invoke_variant(args, name, values, instrumented, setup_tree, continuation)


def combined(args, report, batches, control, previous, continuation, setup_tree, metadata, gpu, output_tree):
    """Compare the selected combined gates with the previous pair and original."""
    merged = combined_schedule(args, previous, metadata, gpu)
    # Release deserialization scratch space before command-buffer warmup.
    bench.clean_frontend()
    schedules = {"original": control, "previous": previous, "combined": merged}
    for label in args.fixtures:
        values = tuple(jax.tree.leaves(batches[label]))
        calls = {name: invoke_variant(args, name, values, schedule, setup_tree, continuation)
                 for name, schedule in schedules.items()}
        row = report["cases"][label] = {}
        first = label == args.fixtures[0]
        warm_calls = ({name: warm_variant(args, report, name, values, schedule, setup_tree, continuation)
                       for name, schedule in schedules.items()} if first else calls)
        baseline_result = warm_calls["original"]()
        expected = bench.to_host(baseline_result)
        row["accepted"] = int(expected[-1].sum())
        if label == "drag":
            check_drag(args, row, batches[label][0], baseline_result, output_tree)
        if label == args.fixtures[0]:
            bench.clean_frontend()
        bench._report(report, args.output, label + "_original_ready")
        row["audit"], row["parity"] = {}, {}
        for name in ("previous", "combined"):
            row["audit"][name] = []
            row["parity"][name] = moves.check_leaves(warm_calls[name](audit=row["audit"][name]), expected)
            if label == args.fixtures[0]:
                bench.clean_frontend()
            bench._report(report, args.output, f"{label}_{name}_parity")
        if label == args.fixtures[0]:
            for call in calls.values():
                jax.block_until_ready(call())
        bench._report(report, args.output, label + "_parity")
        optim.paired_timing(calls, args.rounds, row, args.output, report=report)
        normalize_throughput(row)
        if args.profile and label in ("mixed", "no_moves", "scheduler", "replacement"):
            moves.profile_calls(calls, label)
        bench._report(report, args.output, label + "_timed")


def separate(args, report, batches, schedule, continuation, setup_tree, output_tree):
    """Repeat the same replay separately when combined warmup reaches the RSS guard."""
    name = args.only
    path = args.output.parent / "public-reference.pickle"
    references = {} if name == "original" else saved.read_pickle(path)
    for label in args.fixtures:
        values = tuple(jax.tree.leaves(batches[label]))
        call = invoke_variant(args, name, values, schedule, setup_tree, continuation)
        warm = (warm_variant(args, report, name, values, schedule, setup_tree, continuation)
                if label == args.fixtures[0] else call)
        row = report["cases"][label] = {"audit": {}, "parity": {}}
        if name == "original":
            result = warm()
            expected = references[label] = bench.to_host(result)
            row["accepted"] = int(expected[-1].sum())
            if label == "drag":
                check_drag(args, row, batches[label][0], result, output_tree)
        else:
            row["audit"][name] = []
            row["parity"][name] = moves.check_leaves(warm(audit=row["audit"][name]), references[label])
            row["accepted"] = int(references[label][-1].sum())
        bench._report(report, args.output, label + "_parity")
        optim.paired_timing({name: call}, args.rounds, row, args.output, report=report)
        normalize_throughput(row)
        if args.profile and label in ("mixed", "no_moves", "scheduler", "replacement"):
            moves.profile_calls({name: call}, label)
        bench._report(report, args.output, label + "_timed")
    if name == "original":
        saved.write_pickle(path, references)


def main():
    """Guard each native-width run and keep artifacts reproducible."""
    args = arguments()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
    jax.config.update("jax_enable_compilation_cache", False)
    flags = os.environ.get("XLA_FLAGS", "")
    if ("--xla_gpu_enable_command_buffer=" in flags.split()) != (args.buffers == "off"):
        raise ValueError("The requested command-buffer mode does not match XLA_FLAGS")
    report = {"width": args.width, "buffers": args.buffers, "mode": args.mode,
              "xla_flags": flags, "cache_enabled": False, "rss_limit_mib": args.rss_limit_mib,
              "stages": {}, "cases": {}, "candidates": args.candidate, "queue": args.queue,
              "cpu_affinity": sorted(os.sched_getaffinity(0))}
    bench._report(report, args.output, "starting")
    if args.rss_limit_mib:
        Thread(target=bench._watch_rss, args=(args.rss_limit_mib, report, args.output), daemon=True).start()
    Thread(target=bench.watch_stage_progress, args=(report, args.output), daemon=True).start()
    gpu, cpu = jax.devices("gpu")[0], jax.devices("cpu")[0]
    metadata = bench.archive_metadata(gpu, args)
    if args.mode in ("screen", "build"):
        with jax.default_device(gpu):
            for name in args.candidate:
                build_one(args, report, name, metadata, gpu)
                bench.clean_frontend()
    elif args.mode == "compare":
        with jax.default_device(gpu):
            compare_stage(args, report, metadata, gpu)
    else:
        batches, carry_tree, setup_tree, prepare_tree = make_fixtures(args, cpu, gpu)
        bench.clean_frontend()
        bench._report(report, args.output, "fixtures_ready")
        with jax.default_device(gpu):
            control, previous, output_tree = previous_schedules(args, gpu, metadata)
            continuation = jax.jit(partial(optim.any_eligible, carry_tree))
            bench._report(report, args.output, "control_loaded")
            if args.mode == "capture":
                capture(args, report, batches, control, previous, continuation, setup_tree,
                        stage_trees(args, prepare_tree, carry_tree, setup_tree))
            elif args.only:
                schedule = (control if args.only == "original" else previous if args.only == "previous"
                            else combined_schedule(args, previous, metadata, gpu))
                del control, previous
                bench.clean_frontend()
                separate(args, report, batches, schedule, continuation, setup_tree, output_tree)
            else:
                combined(args, report, batches, control, previous, continuation, setup_tree, metadata, gpu, output_tree)
    bench._report(report, args.output, "complete")


if __name__ == "__main__":
    main()
