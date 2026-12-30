"""Fixed-width damage experiments for the staged battle runner."""
from collections import Counter
from dataclasses import dataclass
from functools import partial
import hashlib
from time import perf_counter

import jax
import jax.numpy as jnp
import numpy as np

from ninjax.enums.moves import HitRule
from tools.staged import staged_event_donation as donation
from tools import phase_six_damage as damage
from tools.staged import staged_route_experiments as routes
from tools.staged import staged_pending_events as pending_events


@dataclass(frozen=True)
class AbstractLeaf:
    """Hold JAX shape metadata without presenting as a concrete array to Move."""

    spec: jax.ShapeDtypeStruct


def flatten_call(*leaves, tree, function, output_trees):
    """Reconstruct typed operands only inside the trace, returning flat arrays."""
    output, output_tree = jax.tree.flatten(function(*tree.unflatten(leaves)))
    output_trees.append(output_tree)
    return tuple(output)


def lower_flat(function, *example, donate_argnums=()):
    """Lower a custom-PyTree callable at a flat Stage ABI."""
    leaves, tree = jax.tree.flatten(example)
    output_trees = []
    traced = partial(flatten_call, tree=tree, function=function, output_trees=output_trees)
    specs = [leaf.spec if isinstance(leaf, AbstractLeaf) else leaf for leaf in leaves]
    return jax.jit(traced, donate_argnums=donate_argnums).lower(*specs), output_trees[-1]


def to_array(leaf):
    """Read one output leaf, exposing the words of typed PRNG keys."""
    if jax.dtypes.issubdtype(leaf.dtype, jax.dtypes.prng_key):
        leaf = jax.random.key_data(leaf)
    return np.asarray(leaf)


def compare_outputs(reference, candidate):
    """Return paths of differing output leaves without materializing both trees on the host."""
    ref_paths, ref_tree = jax.tree_util.tree_flatten_with_path(reference)
    cand_paths, cand_tree = jax.tree_util.tree_flatten_with_path(candidate)
    if ref_tree != cand_tree:
        return ["output PyTree structures differ"]
    differences = []
    for (path, first), (_, second) in zip(ref_paths, cand_paths, strict=True):
        a, b = to_array(first), to_array(second)
        if a.shape != b.shape or a.dtype != b.dtype or not np.array_equal(a, b, equal_nan=True):
            differences.append(jax.tree_util.keystr(path))
    return differences


def indices(mask, *, capacity):
    """Return stable gather positions and the untruncated lane count."""
    return jnp.count_nonzero(mask), jnp.nonzero(mask, size=capacity, fill_value=0)[0]


def compact_update(original, operands, positions, count, *, compute):
    """Gather, execute, and scatter without writing padded lanes."""
    with jax.named_scope("phase6a_gather"):
        inputs = jax.tree.map(lambda leaf: leaf[positions], operands)
        enabled = jnp.arange(positions.size) < count
    with jax.named_scope("phase6a_execute"):
        updated = compute(inputs, enabled)
    with jax.named_scope("phase6a_scatter"):
        width = jax.tree.leaves(original)[0].shape[0]
        positions = jnp.where(enabled, positions, width)
        return jax.tree.map(lambda old, new: old.at[positions].set(new, mode="drop"),
                            original, updated)


def operands(data):
    """Extract the live damage operands and production route predicate."""
    key, state, player, move, _, _, delayed, effects, ready, branch, forced = routes._selected_inputs(data)
    return (key, state, player, move), routes._eligible("damage", delayed, effects, ready, branch, forced)


def start_lane(key, state, player, move, eligible):
    """Sample the hit policy and execute its first eligible attempt."""
    return damage.start_hit_sequence(key, state, player, move, hit_loop_eligible=eligible)


def needs_lane(carry, player, move, eligible):
    """Test the production predicate for another attempt."""
    return damage.needs_continuation(carry, player, move, hit_loop_eligible=eligible)


def first_hit(route, eligible):
    """Prepare a full-width carry and identify live continuation lanes."""
    carry = jax.vmap(start_lane)(*route, eligible)
    return carry, jax.vmap(needs_lane)(carry, *route[2:], eligible)


def continuation_count(route, eligible):
    """Count lanes that would enter A7 continuation in an untimed replay."""
    _, mask = first_hit(route, eligible)
    return jnp.count_nonzero(mask)


def continue_lane(carry, player, move, enabled, *, extra_invariants=()):
    """Advance one eligible compacted lane through its remaining hits."""
    return damage.continue_hit_sequence(carry, player, move, hit_loop_eligible=enabled,
                                        extra_invariants=extra_invariants)


def continue_group(route, enabled, *, extra_invariants=()):
    """Resolve remaining hits for a gathered group."""
    return jax.vmap(partial(continue_lane, extra_invariants=extra_invariants))(*route, enabled)


def reduced_loop(route, eligible):
    """Run the shared loop from hit zero with the additional invariant fields."""
    carry = jax.vmap(damage.initialize_hit_sequence)(*route)
    carry = continue_group((carry, *route[2:]), eligible, extra_invariants=damage.EXTRA_INVARIANTS)
    return finish_hits(route, eligible, carry)


def gated_reduced_loop(route, eligible):
    """Mirror the production batch-wide gate for the reduced loop."""
    return jax.lax.cond(jnp.any(eligible), reduced_loop, keep_route, route, eligible)


def keep_route(route, eligible):
    """Preserve key and state when no lane takes the damage branch."""
    return route[:2]


def select_lanes(mask, updated, original):
    """Keep all original leaves on skipped lanes, including typed keys."""
    return jax.tree.map(
        lambda new, old: jnp.where(mask.reshape((-1,) + (1,) * (old.ndim - 1)), new, old),
        updated, original)


def finish_hits(route, eligible, carry):
    """Finalize damage once while preserving the skipped lanes."""
    result = jax.vmap(damage.finish_hit_sequence)(carry, *route[2:])
    return select_lanes(eligible, result, route[:2])


def finish_compact(operands, enabled):
    """Finalize gathered eligible lanes, preserving padding through scatter."""
    carry, player, move = operands
    return jax.vmap(damage.finish_hit_sequence)(carry, player, move)


def single_lane(key, state, player, move, enabled):
    """Run a dedicated single hit on a lane from the homogeneous group."""
    return damage.do_single_hit(key, state, player, move, 0, 0, hit_loop_eligible=enabled)


def single_group(route, enabled):
    """Apply the dedicated single-hit executable to a dense masked batch."""
    return select_lanes(enabled, jax.vmap(single_lane)(*route, enabled), route[:2])


def multi_lane(key, state, player, move, enabled):
    """Execute the production hit loop on a lane in the multi-hit group."""
    return damage.multi_hit.resolve_multi_hit(key, state, player, move, hit_loop_eligible=enabled,
                                              buffered_hits=False)


def multi_group(route, enabled):
    """Run the compact multi-hit group."""
    return jax.vmap(multi_lane)(*route, enabled)


def single_hit_mask(move):
    """Classify the single-hit group while keeping Beat Up in the loop group."""
    return (move.hit_rule[:, 0] == HitRule.SINGLE) & (move.identifier[:, 0] != 251)


def mixed_group(move, eligible):
    """Check whether a homogeneous-only executable can accept this pass."""
    return jnp.any(eligible & ~single_hit_mask(move))


def groups(move, eligible, *, capacity):
    """Classify selected moves and build multi-hit gather indices."""
    single = single_hit_mask(move)
    count, positions = indices(eligible & ~single, capacity=capacity)
    return count, positions, eligible & single


def any_eligible(eligible):
    """Return the batch-wide damage predicate for the empty-stage gate."""
    return jnp.any(eligible)


def _device_continuation(route, eligible, *, capacity, extra_invariants=()):
    """Keep continuation selection, overflow fallback, and scattering on device."""
    continuation = (partial(continue_group, extra_invariants=extra_invariants)
                    if extra_invariants else continue_group)

    def execute(args):
        route, eligible = args
        carry, mask = first_hit(route, eligible)
        count, positions = indices(mask, capacity=capacity)

        def full(_):
            return select_lanes(eligible, multi_group(route, eligible), route[:2])

        def compact(_):
            updated = jax.lax.cond(
                count > 0,
                lambda carry: compact_update(carry, (carry, *route[2:]), positions, count,
                                             compute=continuation),
                lambda carry: carry,
                carry,
            )
            return finish_hits(route, eligible, updated)

        return jax.lax.cond(count > capacity, full, compact, operand=None)

    return jax.lax.cond(jnp.any(eligible), execute, lambda args: args[0][:2], (route, eligible))


def device_continuation(route, eligible, *, capacity, extra_invariants=()):
    """Run the A7 damage route with optional isolated transition rows.

    The local writer spans the first hit, continuation, and finalization.
    An overflowing lane replays the complete route from its original key and
    history, including when the continuation bucket itself overflows.
    """
    execute = partial(_device_continuation, capacity=capacity, extra_invariants=extra_invariants)
    if pending_events.ENABLED:
        return pending_events.run_pending_route(route, eligible, execute=execute)
    return execute(route, eligible)


def build_damage(case, capacity, tree, example, fallback, compile_stage, *, a5_base="A2"):
    """Compile a route replacement with explicit count transfer and fallback."""
    if case not in ("A1", "A2", "A3", "A4", "A5", "A6", "A7", "A8", "A7-narrow"):
        raise ValueError(f"Unknown damage experiment {case}")
    if donation.mode("damage") != "off":
        if case not in ("A7", "A7-narrow"):
            raise ValueError("Damage donation is supported only for A7")
        donation.assert_context_is_core(tree, example)
    unpack = compile_stage("route-operands", partial(flat_operands, tree=tree), *example)
    route, eligible = unpack.output_signature
    prefix = f"{case}-{capacity}"
    strategy = a5_base if case == "A5" else "A2" if case in ("A6", "A8") else case
    index_args = (AbstractLeaf(jax.ShapeDtypeStruct((capacity,), jnp.int32)),
                  AbstractLeaf(jax.ShapeDtypeStruct((), jnp.int32)))
    if strategy in ("A7", "A7-narrow"):
        function = partial(device_continuation, capacity=capacity)
        if strategy == "A7-narrow":
            function = partial(function, extra_invariants=damage.EXTRA_INVARIANTS)
        device = compile_stage(prefix + ".device", function,
                               route, eligible)
    elif strategy == "A2":
        first = compile_stage("first-hit", first_hit, route, eligible)
        carry, mask = first.output_signature
        index = compile_stage(f"continuation-index-{capacity}", partial(indices, capacity=capacity), mask)
        finish = compile_stage("finish-hits", finish_hits, route, eligible, carry)
        continuation = partial(continue_group, extra_invariants=damage.EXTRA_INVARIANTS if case == "A5" else ())
        compact_name = f"A2-{capacity}" if case in ("A6", "A8") else prefix
        compact = compile_stage(compact_name + ".compact", partial(compact_update, compute=continuation),
                                carry, (carry, *route[2:]), *index_args)
        if case == "A6":
            gate = compile_stage("damage-eligible", any_eligible, eligible)
        if case == "A8":
            final_capacity = 16384
            final_index = compile_stage("finalization-index-16384",
                                        partial(indices, capacity=final_capacity), eligible)
            final_index_args = (AbstractLeaf(jax.ShapeDtypeStruct((final_capacity,), jnp.int32)),
                                AbstractLeaf(jax.ShapeDtypeStruct((), jnp.int32)))
            compact_finish = compile_stage(
                prefix + ".compact-finish", partial(compact_update, compute=finish_compact),
                route[:2], (carry, *route[2:]), *final_index_args)
    elif strategy == "A4":
        reduced = compile_stage("reduced", gated_reduced_loop, route, eligible)
    else:
        single = compile_stage("single", single_group, route, eligible)
        if strategy == "A1":
            mixed = compile_stage("homogeneous-check", mixed_group, route[-1], eligible)
        else:
            group = compile_stage(prefix + ".groups", partial(groups, capacity=capacity), route[-1], eligible)
            compute = reduced_loop if case == "A5" else multi_group
            compact = compile_stage(prefix + ".compact", partial(compact_update, compute=compute),
                                    route[:2], route, *index_args)
    context_size = tree.children()[0].num_leaves
    key_state_size = len(jax.tree.leaves(route[:2]))

    def run(*values):
        """Apply the candidate while preserving the original flat stage ABI."""
        *route, selected = unpack.flat(*values)
        if strategy in ("A7", "A7-narrow"):
            result = device.flat(*route, selected)
        elif strategy == "A4":
            result = reduced.flat(*route, selected)
        elif strategy == "A1":
            if bool(jax.device_get(mixed.flat(*route[key_state_size + 1:], selected)[0])):
                return fallback(*values)
            result = single.flat(*route, selected)
        elif strategy == "A2":
            if case == "A6" and not bool(jax.device_get(gate.flat(selected)[0])):
                return values[:context_size] + tuple(route[:key_state_size])
            *carry, mask = first.flat(*route, selected)
            count, positions = index.flat(mask)
            live = int(jax.device_get(count))
            if live > capacity:
                del carry, route
                return fallback(*values)
            if live:
                carry = compact.flat(*carry, *carry, *route[key_state_size:], positions, count)
            if case == "A8":
                final_count, final_positions = final_index.flat(selected)
                final_live = int(jax.device_get(final_count))
                if final_live > 16384:
                    result = finish.flat(*route, selected, *carry)
                elif final_live:
                    result = compact_finish.flat(*route[:key_state_size], *carry, *route[key_state_size:],
                                                 final_positions, final_count)
                else:
                    result = tuple(route[:key_state_size])
            else:
                result = finish.flat(*route, selected, *carry)
        else:
            count, positions, single_mask = group.flat(*route[key_state_size + 1:], selected)
            live = int(jax.device_get(count))
            if live > capacity:
                return fallback(*values)
            result = single.flat(*route, single_mask)
            if live:
                result = compact.flat(*result, *route, positions, count)
        return values[:context_size] + tuple(result)

    return run


def flat_operands(*values, tree):
    """Extract routed operands from an existing flattened stage boundary."""
    return operands(tree.unflatten(values))


class FlatExecutable:
    """Adapt an explicitly compiled flat executable to typed inputs and outputs."""

    def __init__(self, executable, output_tree, output_info, donated=()):
        self.executable, self.output_tree, self.donated = executable, output_tree, donated
        self.output_signature = output_tree.unflatten([
            AbstractLeaf(jax.ShapeDtypeStruct(value.shape, value.dtype)) for value in output_info])

    def __call__(self, *args):
        """Call the flat executable and rebuild its typed results."""
        return self.output_tree.unflatten(self.executable(*donation.unique_inputs(tuple(jax.tree.leaves(args)), self.donated)))

    def flat(self, *leaves):
        """Call the staged ABI without reconstructing or normalizing typed operands."""
        return self.executable(*donation.unique_inputs(leaves, self.donated))


def diagnose_hits(route, eligible):
    """Replay the hit loop separately to retain exact per-lane cursors."""
    carry, _ = first_hit(route, eligible)
    carry = continue_group((carry, *route[2:]), eligible)
    return jax.vmap(diagnostic_lane)(carry, *route[2:], eligible)


def diagnostic_lane(carry, player, move, eligible):
    """Expose attempt, hit, exit, and damage rule metadata for one lane."""
    return damage.sequence_diagnostics(carry, player, move, hit_loop_eligible=eligible)


class Compiler:
    """Record backend time and persistent-cache use for research stages."""

    def __init__(self, checkpoint=None, *, fingerprints=False):
        """Optionally record phase boundaries without changing executable inputs."""
        self.fingerprints = fingerprints
        self.checkpoint = checkpoint
        self.events = Counter()
        self.report = {}
        jax.monitoring.register_event_listener(self._record)

    def _record(self, event):
        """Count persistent-cache monitoring events emitted by JAX."""
        if event.startswith("/jax/compilation_cache/"):
            self.events[event.rsplit("/", 1)[-1]] += 1

    def close(self):
        """Unregister this session's monitoring listener."""
        jax.monitoring.unregister_event_listener(self._record)

    def __call__(self, label, function, *example):
        """Lower a flat boundary and compile or load an explicit executable."""
        start = perf_counter()
        if self.checkpoint:
            self.checkpoint("variant_lower_start", stage=label)
        setting = donation.mode("damage") if label.startswith("A7-") and ".device" in label else "off"
        donate = donation.indices(example, setting)
        lowered, tree = lower_flat(function, *example, donate_argnums=donate)
        row = {"lower_seconds": perf_counter() - start, "donation": setting, "donate_argnums": donate}
        if self.fingerprints or jax.config.jax_explain_cache_misses:
            row["stablehlo_sha256"] = hashlib.sha256(lowered.as_text().encode()).hexdigest()
        if self.checkpoint:
            self.checkpoint("variant_lower_end", stage=label)
        before = self.events.copy()
        start = perf_counter()
        executable = lowered.compile()
        row["compile_or_cache_load_seconds"] = perf_counter() - start
        if self.checkpoint:
            self.checkpoint("variant_build_end", stage=label)
        row["cache_events"] = dict(self.events - before)
        cost = executable.memory_analysis()
        if cost is not None:
            row["memory_bytes"] = {name: getattr(cost, name) for name in (
                "argument_size_in_bytes", "output_size_in_bytes", "temp_size_in_bytes",
                "alias_size_in_bytes", "generated_code_size_in_bytes") if hasattr(cost, name)}
        self.report[label] = row
        return FlatExecutable(executable, tree, lowered.out_info, donate)
