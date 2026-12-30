"""Compile the gated replay directly from source at the requested vmap width."""
from contextlib import nullcontext
import argparse
from functools import partial
import os

import jax

from tools import benchmark_move_pipeline as moves
from tools import benchmark_merged_routing as merged
from tools import benchmark_staged_optimizations as optim
from tools import benchmark_staged_step as bench
from tools.staged import staged_action_gate_candidates as actions
from tools.staged import staged_condition_event_candidate as conditions
from tools.staged import staged_field_gate_candidate as field
from tools.staged import staged_forced_switch_gate_candidate as forced
from tools.staged import staged_prepare_gate_candidate as prepare
from tools.staged import staged_queue_gates as queue
from tools.staged import staged_route_experiments as routes
from tools.staged import staged_route_commit as route_commit
from tools.staged import staged_setup_mask_candidate as setup


def finalize_fused(data):
    """Compose scalar finalizers for the fused boundary."""
    return bench.finalize_move(bench.finalize_hit(data))


def lower_stage(name, function, values, tree, *, boundaries, queue_only, experiment="control",
                capture_route=None, routing_options=(), routing_audit=None, status_capacity=0):
    """Infer original stage trees and substitute compatible gated executables."""
    trees = []
    mapped = partial(bench.batch_stage, function=function, input_tree=tree,
                     output_trees=trees, mapping="vmap")
    if not queue_only and name == "attempt_route" and experiment == "route-compact":
        audit = routing_audit.setdefault("R0", {}) if routing_audit is not None else None
        return route_commit.lower_route(function, values, tree, audit)
    if not queue_only and name in ("damage", "status"):
        if capture_route is not None:
            capture_route(name, tree, values)
        lowered, adapter, _ = routes.lower_route_candidate(
            name, "gated_compact", values, tree,
            status_capacity=status_capacity if name == "status" else 0,
            scalar_stats=name == "damage" and experiment == "scalar-stats",
            donate=experiment in ("donate", "fusion-donate", "routing-split-donate"))
        return lowered, tree, adapter
    if name == "finalize_fused":
        return forced.lower_fused_finalizers(values, tree), boundaries["setup_action"], None
    adapter = None
    if not queue_only and name == "finalize_move" and "R1" in routing_options:
        audit = routing_audit.setdefault("R1", {}) if routing_audit is not None else None
        lowered, output, adapter = route_commit.lower_route(function, values, tree, audit)
        if output != boundaries["setup_action"]:
            raise ValueError("Move bypass requires identical setup and finalization trees")
        return lowered, output, adapter
    if not queue_only and name == "setup_action" and "R2" in routing_options:
        jax.eval_shape(mapped, *values)
        audit = routing_audit.setdefault("R2", {}) if routing_audit is not None else None
        lowered, adapter = setup.lower_compact_candidate(values, tree, audit)
        boundaries[name] = trees[-1]
        return lowered, trees[-1], adapter
    if not queue_only and name == "finalize_hit":
        lowered, adapter = forced.lower_candidate(name, values, tree)
        context, key, state = jax.tree.unflatten(tree, values)
        return lowered, jax.tree.structure((context[0], key, state)), adapter

    candidates = {"setup_action": (setup, "setup_idle")}
    if not queue_only:
        candidates.update(prepare=(prepare, "prepare"), finish=(field, "finish_delayed"))
    adapter = None
    if name in candidates or (not queue_only and name == "dispatch_other"):
        # The optimized adapters return flat leaves. Recover their public layout
        # by tracing the original boundary without compiling a second executable.
        jax.eval_shape(mapped, *values)
        if name == "dispatch_other":
            lowered, adapter = actions.lower_compact_dispatch(values, tree), actions.compact_adapter(tree)
        else:
            module, variant = candidates[name]
            lowered, adapter = module.lower_candidate(variant, values, tree)
    else:
        lowered = jax.jit(mapped).lower(*values)
    output = trees[-1]
    if name in ("prepare", "setup_action"):
        boundaries[name] = output
    if name == "finalize_move" and output != boundaries["setup_action"]:
        raise ValueError("Move bypass requires identical setup and finalization trees")
    if name == "retire_action" and output != boundaries["prepare"]:
        raise ValueError("Queued passes must preserve the carry tree")
    return lowered, output, adapter


def build(stages, arguments, options, report, *, queue_only, experiment="control", capture_route=None):
    """Compile one queued pass and bind the same gates for every timed step."""
    entry, queued, ending = stages
    if not queue_only:
        if queued[1:4] != (bench.attempt, bench.select_move, bench.route_hit):
            raise ValueError("Unexpected routing stages")
        if experiment in ("routing-split", "routing-split-donate"):
            queued = (queued[0], queued[1], merged.merged_route, *queued[4:])
        elif experiment != "routing-unfused":
            queued = (queued[0], moves.attempt_route, *queued[4:])
        if experiment in ("fusion", "fusion-donate"):
            index = queued.index(bench.finalize_hit)
            if queued[index + 1] != bench.finalize_move:
                raise ValueError("Expected adjacent hit and move finalizers")
            queued = (*queued[:index], finalize_fused, *queued[index + 2:])
    report["experiment"] = experiment
    report["schedule"] = "queue-only" if queue_only else "optimized"
    routing_options = tuple(name for name in ("R1", "R2")
                            if os.environ.get(f"NINJAX_ROUTE_{name}") == "1")
    routing_audit = {}
    if not queue_only and (routing_options or experiment == "route-compact"):
        report["routing_audit"] = routing_audit
        report["routing_options"] = routing_options
    boundaries = {}
    stage_pool = getattr(options, "stage_pool", None)
    if stage_pool is not None:
        stage_pool.boundaries = boundaries
    report["status_capacity"] = getattr(options, "status_capacity", 0)
    lower = partial(lower_stage, status_capacity=report["status_capacity"], boundaries=boundaries, queue_only=queue_only, experiment=experiment,
                    capture_route=capture_route, routing_options=routing_options, routing_audit=routing_audit)
    with conditions.grouped_conditions() if experiment == "grouped" else nullcontext():
        compiled, tree = bench.compile_stages((entry, queued, ending), options=options,
                                          report=report, arguments=arguments, lower_stage=lower, stage_pool=stage_pool)
    continuation = jax.jit(partial(optim.any_eligible, boundaries["prepare"]))
    run = partial(queue.invoke, jax.tree.leaves(arguments), compiled, boundaries["setup_action"],
                  continuation, variant="hybrid" if experiment == "hybrid" else "tail",
                  setup_mask=True, setup_idle=True,
                  release_carry=options.release_buffers)
    return run, tree


def main():
    """Share the baseline fixture, scalar oracle, timing and telemetry code."""
    parser = argparse.ArgumentParser(add_help=False)
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--queue-only", action="store_true")
    group.add_argument("--experiment", default="control",
                       choices=("control", "scalar-stats", "hybrid", "fusion", "donate",
                                "fusion-donate", "grouped", "routing-split",
                                "routing-split-donate", "routing-unfused"))
    args, remaining = parser.parse_known_args()
    bench.main(schedule_builder=partial(build, queue_only=args.queue_only,
                                        experiment=args.experiment), argv=remaining)


if __name__ == "__main__":
    main()
