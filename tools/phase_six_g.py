"""Local packed-event writer screen. No battle state or PRNG inputs are donated."""
import argparse
from collections import Counter
from functools import partial
import json
from pathlib import Path
import re
import resource
from time import perf_counter

import jax
import jax.numpy as jnp
import numpy as np

from ninjax.records.events import (EventBuffer, EventKind, CAPACITY, PACKED_EVENTS,
                                   STORAGE_COLUMNS, _record_condition)
from ninjax.side.state import EventContext
from tools.staged.staged_condition_event_candidate import _append_condition_changes

CASES = ("R0", "R1", "R2", "R3", "R4", "R5", "R6", "R7", "R8", "R9", "R10", "R11", "R12")
CONDITIONS = ("C0", "C1", "C2", "C3")
FIELDS = ("data", "hp_fraction_change", "apparent_slot", "apparent_switch_to")


def payload(events):
    """Return four per-row arrays, leaving counters in the functional carry."""
    return tuple(getattr(events, field) for field in FIELDS)


def result(events, arrays, count, overflow):
    """Reassemble the public buffer without changing field dtypes."""
    return events.replace(**dict(zip(FIELDS, arrays, strict=True)), count=count, overflow=overflow)


def scatter_one(events, item):
    """Model one packed append with a dropped index on disabled or full lanes."""
    enabled, *values = item
    room = events.count < events.data.shape[0]
    emit = enabled & room
    index = jnp.where(emit, events.count, events.data.shape[0])
    arrays = [a.at[index].set(v, mode="drop") for a, v in zip(payload(events), values, strict=True)]
    return result(events, arrays, events.count + emit, events.overflow | (enabled & ~room)), None


def functional(events, items):
    """Apply ordered functional appends under vmap."""
    return jax.lax.scan(scatter_one, events, items)[0]


def grouped(events, items):
    """Scatter a group once using stable ranks and distinct dropped positions."""
    enabled, *values = items
    capacity = events.data.shape[0]
    ranks = jnp.cumsum(enabled, dtype=jnp.int32)
    dest = events.count + ranks - 1
    indices = jnp.where(enabled & (dest < capacity), dest, capacity + jnp.arange(enabled.size))
    arrays = [a.at[indices].set(v, mode="drop", unique_indices=True)
              for a, v in zip(payload(events), values, strict=True)]
    end = events.count + ranks[-1]
    return result(events, arrays, jnp.minimum(capacity, end), events.overflow | (end > capacity))


def ref_step(carry, item, *, refs, lanes):
    """Use valid read/modify/write indices for disabled, rejected and full lanes."""
    count, overflow = carry
    enabled, *values = item
    capacity = refs[0].shape[-2]
    fits = count < capacity
    write = enabled & fits
    pos = jnp.minimum(count, capacity - 1)
    index = pos if lanes is None else (lanes, pos)
    for ref, value in zip(refs, values, strict=True):
        mask = write[..., None] if value.ndim > write.ndim else write
        ref[index] = jnp.where(mask, value, ref[index])
    return (count + write, overflow | (enabled & ~fits)), None


def ref_scan(events, items, *, batched):
    """Compare refs inside vmap with a single explicit batch of refs."""
    refs = tuple(map(jax.new_ref, payload(events)))
    lanes = jnp.arange(events.count.size) if batched else None
    if batched:
        items = jax.tree.map(lambda x: jnp.swapaxes(x, 0, 1), items)
    step = partial(ref_step, refs=refs, lanes=lanes)
    count, overflow = jax.lax.scan(step, (events.count, events.overflow), items)[0]
    return result(events, tuple(map(jax.freeze, refs)), count, overflow)


def grouped_ref(events, items):
    """Write stable enabled rows into distinct in-bounds slots, masking the rest."""
    enabled, *values = items
    width, size = enabled.shape
    capacity = events.data.shape[1]
    if size > capacity:
        raise ValueError("A grouped ref write requires at most capacity candidate rows")
    lanes = jnp.arange(width)[:, None]
    order = jax.vmap(partial(jnp.nonzero, size=size, fill_value=0))(enabled)[0]
    end = events.count + enabled.sum(axis=1, dtype=jnp.int32)
    positions = events.count[:, None] + jnp.arange(size)
    write = positions < jnp.minimum(end[:, None], capacity)
    index = (lanes, positions % capacity)
    arrays = []
    for array, value in zip(payload(events), values, strict=True):
        ref = jax.new_ref(array)
        mask = write[..., None] if array.ndim == 3 else write
        ref[index] = jnp.where(mask, value[lanes, order], ref[index])
        arrays.append(jax.freeze(ref))
    return result(events, arrays, jnp.minimum(capacity, end), events.overflow | (end > capacity))


def pending(item):
    """Produce only a small pending row in a vmapped, pure conditional."""
    return jax.lax.cond(item[0], lambda x: x, lambda x: jax.tree.map(jnp.zeros_like, x), item)


def branch_step(events, item):
    """Model a speculative update with a whole-buffer branch result."""
    return jax.lax.cond(item[0], scatter_one, lambda old, _: (old, None), events, item)


def conditional_scan(events, items):
    """Carry the entire queue through repeated per-lane conditionals."""
    return jax.lax.scan(branch_step, events, items)[0]


def external(events, items):
    """Write caller-owned batched refs and return only the counters."""
    step = partial(ref_step, refs=payload(events), lanes=jnp.arange(events.count.size))
    ordered = jax.tree.map(lambda x: jnp.swapaxes(x, 0, 1), items)
    return jax.lax.scan(step, (events.count, events.overflow), ordered)[0]


def prepare(events, case):
    """Give each invocation independent storage, including all donated leaves."""
    fresh = jax.block_until_ready(jax.tree.map(jnp.array, events))
    if case == "R9":
        fresh = result(fresh, tuple(map(jax.new_ref, payload(fresh))), fresh.count, fresh.overflow)
    return fresh


def invoke(exe, fresh, inputs, case):
    """Include freezing and synchronization of external writes in elapsed time."""
    out = exe(fresh, inputs)
    if case == "R9":
        out = result(fresh, tuple(map(jax.freeze, payload(fresh))), *out)
    return jax.block_until_ready(out)


def condition_writer(events, inputs, *, grouped_rows):
    """Exercise the existing scheduler scan body and the grouped condition prototype."""
    active, illusion, context, before, after = inputs
    if grouped_rows:
        return _append_condition_changes(events, active, illusion, context, before, after)
    kinds = jnp.array([EventKind.WEATHER, EventKind.TERRAIN] + [EventKind.CONDITION] * 22)
    targets = jnp.array([-1, -1] + [0, 1] * 10 + [-1, -1])
    details = jnp.array([0, 0] + [i for i in range(10) for _ in range(2)] + [10, 11])
    record = partial(_record_condition, active_index=active, illusion_slot=illusion,
                     source=context.source, cause=context.cause, move=context.move_id)
    return jax.lax.scan(record, events, (kinds, targets, details, before, after))[0]


def condition_inputs(enabled):
    """Include changed conditions on both sides with active and disguised slots."""
    width = len(enabled)
    index = np.arange(width, dtype=np.int32)
    active = np.stack((index % 6, (index + 1) % 6), axis=1)[..., None]
    illusion = np.stack((index % 6 - 1, (index + 3) % 6 - 1), axis=1)
    context = EventContext(index % 2, index % 14, index % 900)
    return active, illusion, context, np.zeros_like(enabled, dtype=np.int32), enabled.astype(np.int32)


def writer(events, items, *, case):
    """Route identical prepacked candidates to each writer."""
    if case in CONDITIONS:
        return jax.vmap(partial(condition_writer, grouped_rows=case in ("C2", "C3")))(events, items)
    if case in ("R0", "R1", "R12"):
        return jax.vmap(functional)(events, items)
    if case == "R2":
        return jax.vmap(partial(ref_scan, batched=False))(events, items)
    if case in ("R3", "R4", "R8"):
        if case == "R4":
            items = jax.vmap(jax.vmap(pending))(items)
        return ref_scan(events, items, batched=True)
    if case == "R5":
        return grouped_ref(events, items)
    if case in ("R6", "R7"):
        return jax.vmap(grouped)(events, items)
    if case == "R9":
        return external(events, items)
    if case in ("R10", "R11"):
        return jax.vmap(conditional_scan)(events, items)
    raise ValueError(case)


def conditional_ref(x, enabled):
    """Check support for a mutable conditional under a per-lane vmap."""
    ref = jax.new_ref(x)

    def write():
        """Isolate a state effect in just one branch."""
        ref[0] = 7

    jax.lax.cond(enabled, write, lambda: None)
    return jax.freeze(ref)


def fixture(width, size, density, *, capacity=32, seed=904200):
    """Construct mixed pending rows plus partial, exact, full and sticky overflow lanes."""
    rng = np.random.default_rng(seed)
    counts = rng.integers(0, 9, width, dtype=np.int32).clip(max=capacity)
    counts[:5] = [0, capacity - 1, capacity, capacity, max(0, capacity - size)]
    overflow = np.zeros(width, bool)
    overflow[3] = True
    enabled = rng.random((width, size)) < density
    enabled[:5] = True
    enabled[0] = False
    arrays = []
    values = []
    for shape, dtype in [((6,), np.int32), ((), np.float32), ((), np.int32), ((), np.int32)]:
        arrays.append(rng.integers(-10, 10, (width, capacity, *shape)).astype(dtype))
        values.append(rng.integers(-10, 10, (width, size, *shape)).astype(dtype))
    arrays[1] *= np.float32(.03125)
    values[1] *= np.float32(.03125)
    return EventBuffer(arrays[0], arrays[1], counts, overflow, *arrays[2:]), (enabled, *values)


def oracle(events, items):
    """Independent NumPy append, preserving old rows and all disabled writes."""
    output = jax.tree.map(np.copy, events)
    for col in range(items[0].shape[1]):
        live = items[0][:, col]
        full = output.count >= events.data.shape[1]
        output.overflow[:] |= live & full
        active = np.flatnonzero(live & ~full)
        for dest, source in zip(payload(output), items[1:], strict=True):
            dest[active, output.count[active]] = source[active, col]
        output.count[active] += 1
    return output


def build(case, events, items):
    """Lower separately from backend compilation and inspect optimized HLO."""
    donated = (0,) if case in ("R1", "R7", "R8", "R11", "R12", "C1", "C3") else ()
    events = prepare(events, case)
    start = perf_counter()
    lower = jax.jit(partial(writer, case=case), donate_argnums=donated).lower(events, items)
    middle = perf_counter()
    exe = lower.compile()
    end = perf_counter()
    stats = exe.memory_analysis()
    ops = Counter(re.findall(r"\b(copy|scatter|gather|select|while|dynamic-update-slice)\(", exe.as_text()))
    return exe, dict(lower_s=middle-start, build_s=end-middle, alias=stats.alias_size_in_bytes,
                     temp=stats.temp_size_in_bytes, ops=dict(ops))


def screen(width, size, density, repeats, cases):
    """Interleave cases and exclude input refresh, validation and first calls from timing."""
    started = perf_counter()
    events, items = fixture(width, size, density)
    if cases == CONDITIONS:
        items = condition_inputs(items[0])
        expected = None
    else:
        expected = oracle(events, items)
    inputs = jax.block_until_ready(jax.device_put(items))
    setup_s = perf_counter() - started
    compiled, metrics = {}, {}
    for case in cases:
        exe, row = build(case, events, items)
        started = perf_counter()
        original = prepare(events, case)
        fresh = jax.tree.map(jnp.copy, original) if case == "R12" else original
        actual = invoke(exe, fresh, inputs, case)
        row['warmup_s'] = perf_counter() - started
        if case == "R12":
            for x, y in zip(jax.tree.leaves(original), jax.tree.leaves(events), strict=True):
                np.testing.assert_array_equal(x, y)
        if expected is None:
            expected = jax.device_get(actual)
        for x, y in zip(jax.tree.leaves(actual), jax.tree.leaves(expected), strict=True):
            np.testing.assert_array_equal(x, y)
        compiled[case] = exe
        metrics[case] = dict(row, times_ms=[])
    rng = np.random.default_rng(46)
    for _ in range(repeats):
        for case in rng.permutation(cases):
            fresh = prepare(events, case)
            start = perf_counter()
            if case == "R12":
                # Preserve an owner for rollback and time a distinct scratch copy.
                scratch = jax.tree.map(jnp.copy, fresh)
                out = invoke(compiled[case], scratch, inputs, case)
            else:
                out = invoke(compiled[case], fresh, inputs, case)
            metrics[case]['times_ms'].append((perf_counter()-start)*1000)
            del out
    for row in metrics.values():
        row['median_ms'] = float(np.median(row['times_ms']))
    return dict(width=width, size=size, density=density, setup_s=setup_s, metrics=metrics)


def main():
    """Run packed-32 local comparisons with the project persistent cache."""
    parser = argparse.ArgumentParser()
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--width', type=int, default=32768)
    parser.add_argument('--repeats', type=int, default=21)
    args = parser.parse_args()
    if (CAPACITY, PACKED_EVENTS, STORAGE_COLUMNS) != (32, True, 6) or args.width < 5 or args.repeats < 1:
        parser.error('Require packed 32, width >= 5 and positive repeats')
    args.output.parent.mkdir(exist_ok=True, parents=True)
    started = perf_counter()
    cache_events = Counter()

    def on_event(event):
        """Count actual persistent cache events including helper operations."""
        if event.startswith("/jax/compilation_cache/"):
            cache_events[event.split("/")[-1]] += 1

    jax.monitoring.register_event_listener(on_event)
    report = dict(cache_events=cache_events, jax=jax.__version__, device=str(jax.devices()[0]), cache=jax.config.jax_compilation_cache_dir,
                  cache_enabled=jax.config.jax_enable_compilation_cache, cases=[])
    try:
        jax.jit(jax.vmap(conditional_ref))(jnp.zeros((2, 4), jnp.int32), jnp.array([True, False])).block_until_ready()
        report['conditional'] = 'supported'
    except NotImplementedError as error:
        report['conditional'] = str(error)
    for size, density, cases in ((1, .25, CASES), (8, .25, CASES), (24, .02, CASES),
                                 (24, .02, CONDITIONS)):
        record = screen(args.width, size, density, args.repeats, cases)
        report['cases'].append(record)
        report.update(wall_s=perf_counter()-started, peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
        args.output.write_text(json.dumps(report, indent=2))
        print(size, {k:round(v['median_ms'],3) for k,v in record['metrics'].items()}, flush=True)


if __name__ == '__main__':
    main()
