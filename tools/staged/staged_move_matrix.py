"""Compile and load width-specific staged GPU controls for routing experiments."""
from functools import partial
from pathlib import Path
import pickle
import resource
from time import perf_counter

import jax

from tools import benchmark_staged_step as bench
from tools.benchmark_merged_routing import merged_route
from tools.staged.staged_compact_candidates import candidate_adapter, lower_candidate
from tools.staged.staged_route_experiments import lower_route_candidate, route_adapter


def build_archive(archive, inputs, settings, report, device, *, routing_snapshot=None):
    """Compile a merged-route control one stage at a time and save its ABI.

    Inputs are the stacked, device-resident public input PyTree. Settings
    provide mapping, batch_size, workload and output. The caller configures
    the persistent cache and memory watchdog before calling. When supplied,
    routing_snapshot receives the flattened setup and routed outputs and the
    setup output tree after the merged executable has been released.
    """
    if settings.mapping != "vmap":
        raise ValueError("The compact stages require vmap")
    archive = Path(archive)
    archive.mkdir(parents=True, exist_ok=True)
    env = bench.Battle()
    entry, queued, exit_ = bench.step_stages(env)
    stages = (entry, (*queued[:2], merged_route, *queued[4:]), exit_)
    values, tree = jax.tree.flatten(inputs)
    groups = []
    adapters = {}
    setup_tree = None
    setup_values = None
    report.setdefault("stages", {})

    with jax.default_device(device):
        for group in stages:
            names = []
            for function in group:
                name = getattr(function, "func", function).__name__
                started = perf_counter()
                input_tree = tree
                if name in ("damage", "finalize_hit"):
                    lowered, adapter = lower_candidate(name, values, tree)
                    if name == "finalize_hit":
                        context, key, state = jax.tree.unflatten(tree, values)
                        tree = jax.tree.structure((context[0], key, state))
                        del context, key, state
                    adapters[name] = ("compact", input_tree)
                elif name == "status":
                    lowered, adapter, _ = lower_route_candidate(
                        "status", "gated_compact", values, tree)
                    adapters[name] = ("status", input_tree)
                else:
                    output_trees = []
                    mapped = partial(bench.batch_stage, function=function,
                                     input_tree=tree, output_trees=output_trees,
                                     mapping=settings.mapping)
                    lowered = jax.jit(mapped).lower(*values)
                    tree = output_trees[-1]
                    adapter = None
                if name == "setup_action":
                    setup_tree = tree
                row = {
                    "trace_and_lower_seconds": perf_counter() - started,
                    "stablehlo_bytes": len(lowered.as_text().encode()),
                }
                report["stages"][name] = row
                bench.clean_frontend()
                row["rss_before_compile_mib"] = bench.current_rss_mib()
                bench._report(report, settings.output, f"{name}_lowered")
                started = perf_counter()
                executable = lowered.compile()
                row["backend_compile_seconds"] = perf_counter() - started
                row["peak_rss_mib"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024
                bench._report(report, settings.output, f"{name}_compiled")
                with (archive / f"{name}.pickle").open("wb") as target:
                    pickle.dump(bench.serialize_executable.serialize(executable), target,
                                protocol=5)
                result = executable(*values) if adapter is None else adapter(executable, *values)
                values = jax.block_until_ready(result)
                names.append(name)
                del lowered, executable, result
                bench.clean_frontend()
                if name == "setup_action" and routing_snapshot is not None:
                    setup_values = values
                if name == "merged_route" and routing_snapshot is not None:
                    routing_snapshot(setup_values, values, setup_tree)
                    setup_values = None
                    bench.clean_frontend()
            groups.append(tuple(names))

    metadata = bench.archive_metadata(device, settings)
    with (archive / "manifest.pickle").open("wb") as target:
        pickle.dump((metadata, tuple(groups), tree, setup_tree, adapters), target, protocol=5)
    bench._report(report, settings.output, "archived")


def load_archive(archive, settings, device):
    """Return (stages, output_tree, setup_tree) for a matching archive."""
    archive = Path(archive)
    with (archive / "manifest.pickle").open("rb") as source:
        metadata, groups, output_tree, setup_tree, adapters = pickle.load(source)
    if metadata != bench.archive_metadata(device, settings):
        raise ValueError("The archive requires the original device and benchmark configuration")
    stages = []
    for group in groups:
        compiled = []
        for name in group:
            with (archive / f"{name}.pickle").open("rb") as source:
                package = pickle.load(source)
            executable = bench.serialize_executable.deserialize_and_load(
                *package, backend=device.client, execution_devices=(device,))
            if name in adapters:
                kind, input_tree = adapters[name]
                adapter = (candidate_adapter(name, input_tree) if kind == "compact"
                           else route_adapter("status", "gated_compact", input_tree))
                executable = partial(adapter, executable)
            compiled.append((name, executable))
        stages.append(tuple(compiled))
    return tuple(stages), output_tree, setup_tree

