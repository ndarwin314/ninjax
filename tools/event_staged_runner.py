"""Compile a reusable staged battle step for dynamically changing batches."""
from types import SimpleNamespace
import json
import os
from pathlib import Path

import jax

from ninjax.battle.environment import Battle
from tools import benchmark_optimized_step as optimized
from tools import benchmark_staged_step as staged


def compile_runner(example_state, example_action, report_path):
    """Compile once for the given batch shapes and return a reusable step.

    Inputs are batched EpisodeState and BattleAction pytrees. Returned values
    are the batched next state, timestep, and accepted mask. No input buffer is
    donated, so callers can retain the previous state for replay.
    """
    arguments = (example_state, example_action)
    input_tree = jax.tree.structure(arguments)
    options = SimpleNamespace(mapping="vmap", release_buffers=True, output=report_path)
    report = {"stages": {}, "batch_size": int(example_state.phase.shape[0]),
              "persistent_cache_enabled": bool(jax.config.jax_enable_compilation_cache)}
    bound, output_tree = optimized.build(
        staged.step_stages(Battle()), arguments, options, report,
        queue_only=False, experiment="control")

    # Retain only the executable schedule, releasing the initial input leaves.
    invoke, stages, settings = bound.func, bound.args[1:], bound.keywords
    profile_dir = os.environ.get("NINJAX_REALISTIC_PROFILE_DIR")
    profile_steps = {int(value) for value in os.environ.get(
        "NINJAX_REALISTIC_PROFILE_STEPS", "10,50,150").split(",") if value}
    invocation = 0

    def run(state, action):
        """Execute the compiled stages with new battle and action values."""
        nonlocal invocation
        values, tree = jax.tree.flatten((state, action))
        if tree != input_tree:
            raise ValueError("Battle and action pytrees must match the compiled inputs")
        if profile_dir and invocation in profile_steps:
            destination = Path(profile_dir) / f"batch-{invocation:05d}"
            destination.mkdir(parents=True, exist_ok=True)
            audit = []
            with jax.profiler.trace(str(destination), create_perfetto_trace=True):
                result = invoke(values, *stages, **settings,
                                annotate=jax.profiler.TraceAnnotation, audit=audit)
                jax.block_until_ready(result)
            (destination / "queue-audit.json").write_text(json.dumps(audit, indent=2))
        else:
            result = invoke(values, *stages, **settings)
        invocation += 1
        return jax.tree.unflatten(output_tree, result)

    return run
