"""Optional batch-wide move gate for the staged benchmark scheduler."""

from time import perf_counter

import jax
import jax.numpy as jnp

from tools import benchmark_staged_optimizations as optim


@jax.jit
def _has_move(branch):
    """Return whether any lane selected the ordinary move branch."""
    return jnp.any(branch == 0)


def setup_branch_index(setup_tree):
    """Locate the branch leaf in the flattened output of setup_action."""
    metadata = setup_tree.children()[0]
    fields = metadata.children()
    if fields[-2].num_leaves != 1:
        raise ValueError("The action branch must be a single array leaf")
    return sum(field.num_leaves for field in fields[:-2])


def invoke(values, stages, setup_tree, gate=None, *, annotate=None, audit=None):
    """Run a staged step, bypassing move stages for entirely non-move passes.

    The setup and move-finalization stages have the same flattened metadata,
    key and state output layout. When every lane takes a different branch,
    finalization restores those inputs, so they can go directly to the
    switch/recharge stage. The check is batch-wide and leaves active batches
    on the original stage sequence.
    """
    entry, queued, exit_ = stages
    names = [name for name, _ in queued]
    if not names or names[0] != "setup_action":
        raise ValueError("The queued schedule must begin with setup_action")
    if names.count("dispatch_other") != 1 or names[-1] != "retire_action":
        raise ValueError("The queued schedule must end with dispatch_other and retire_action")
    dispatch_index = names.index("dispatch_other")
    if dispatch_index != len(names) - 2 or names[dispatch_index - 1] != "finalize_move":
        raise ValueError("The move stages must end immediately before dispatch_other")

    branch_index = setup_branch_index(setup_tree)
    values = optim.invoke_flat(values, entry, annotation=annotate)
    for index in range(6):
        values = optim.invoke_flat(values, queued[:1], annotation=annotate)
        started = perf_counter()
        if annotate:
            with annotate("ninjax.move_check"):
                has_move = bool(jax.device_get(_has_move(values[branch_index])))
        else:
            has_move = bool(jax.device_get(_has_move(values[branch_index])))
        if audit is not None:
            eligible_lanes = int((jax.device_get(values[branch_index]) == 0).sum())
            audit.append({"pass": index, "has_move": has_move,
                          "eligible_lanes": eligible_lanes})
        if has_move:
            values = optim.invoke_flat(values, queued[1:dispatch_index], annotation=annotate)
        values = optim.invoke_flat(values, queued[dispatch_index:], annotation=annotate)

        if index == 1 and gate is not None:
            started = perf_counter()
            if annotate:
                with annotate("ninjax.continuation_check"):
                    needs_more = bool(jax.device_get(gate(*values)))
            else:
                needs_more = bool(jax.device_get(gate(*values)))
            if audit is not None:
                audit.append({"needs_more": needs_more,
                              "check_ms": 1000 * (perf_counter() - started)})
            if not needs_more:
                break
    return optim.invoke_flat(values, exit_, annotation=annotate)
