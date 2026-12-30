"""Avoid returning routing outputs that directly forward earlier buffers."""
from functools import partial

import jax

from tools import benchmark_staged_step as staged


def _flat_route(*values, tree, function, output_trees):
    """Execute the batched routing stage and retain its output layout."""
    return staged.batch_stage(*values, function=function, input_tree=tree,
                              output_trees=output_trees, mapping="vmap")


def _selected_outputs(*values, function, selected):
    """Return only the unique, non-forwarded leaves of a flat stage."""
    result = function(*values)
    return tuple(result[index] for index in selected)


def _restore_route(executable, *values, layout):
    """Reconstruct the complete routing result from outputs and inputs."""
    result = executable(*values)
    return tuple(values[index] if source == "input" else result[index]
                 for source, index in layout)


def _bytes(var):
    """Estimate the bytes in a traced array, including typed PRNG keys."""
    return var.aval.size * var.aval.dtype.itemsize


def lower_outputs(flat, values, audit=None):
    """Lower a flat stage while bypassing exact JAXPR forwarding and duplicates."""
    graph = jax.make_jaxpr(flat)(*values).jaxpr
    inputs = {var: index for index, var in enumerate(graph.invars)}
    unique = {}
    selected = []
    layout = []
    for index, var in enumerate(graph.outvars):
        if hasattr(var, "val"):
            unique[index] = len(selected)
            selected.append(index)
            layout.append(("output", unique[index]))
        elif var in inputs:
            layout.append(("input", inputs[var]))
        else:
            if var not in unique:
                unique[var] = len(selected)
                selected.append(index)
            layout.append(("output", unique[var]))
    if audit is not None:
        audit.update(
            input_leaves=len(graph.invars),
            input_bytes=sum(_bytes(var) for var in graph.invars),
            output_leaves=len(graph.outvars),
            output_bytes=sum(_bytes(var) for var in graph.outvars),
            forwarded_leaves=sum(source == "input" for source, _ in layout),
            forwarded_bytes=sum(_bytes(var) for var, (source, _) in zip(graph.outvars, layout)
                                if source == "input"),
            repeated_leaves=sum(source == "output" for source, _ in layout) - len(selected),
            unique_output_leaves=len(selected),
            unique_output_bytes=sum(_bytes(graph.outvars[index]) for index in selected),
        )
    lowered = jax.jit(partial(_selected_outputs, function=flat,
                              selected=tuple(selected))).lower(*values)
    return lowered, partial(_restore_route, layout=tuple(layout))


def lower_route(function, values, tree, audit=None):
    """Lower routing while bypassing exact JAXPR forwarding and duplicates."""
    trees = []
    flat = partial(_flat_route, tree=tree, function=function, output_trees=trees)
    lowered, adapter = lower_outputs(flat, values, audit)
    return lowered, trees[-1], adapter
