"""Compare pending and historical writers on vmapped mechanics using a trusted local capture."""
import argparse
from collections import Counter
from functools import partial
import json
from pathlib import Path
import pickle
import re
import resource
from time import perf_counter
from types import SimpleNamespace

import jax
import jax.numpy as jnp
import numpy as np

from ninjax.ability_effects import contact_events, contact_events_compact
from ninjax.battle import residuals
from ninjax.enums.abilities import AbilityEnum as A
from ninjax.enums.items import ItemEnum
from ninjax.moves.effects import cotton_down
from ninjax.records.events import CAPACITY, PACKED_EVENTS, EventKind, emit, gate_events
from ninjax.side.updates import update_active_fields
from tools import benchmark_staged_step as staged


def prepare_lane(state, lane):
    """Mix both players, reflected drops, swaps, contact shields and full queues."""
    player = lane % 2
    own = jnp.array([A.NONE, A.DEFIANT, A.COMPETITIVE, A.MIRROR_ARMOR, A.INTIMIDATE])[lane % 5]
    other = jnp.array([A.MUMMY, A.LINGERING_AROMA, A.WANDERING_SPIRIT, A.NONE])[lane % 4]
    item = jnp.where(lane % 7 == 0, ItemEnum.ABILITY_SHIELD, ItemEnum.LEFTOVERS)
    state = update_active_fields(state, player, ability=own[None], item=item[None])
    state = update_active_fields(state, 1-player, ability=other[None])
    events = state.events
    count = jnp.where(lane % 13 == 0, CAPACITY, jnp.where(lane % 11 == 0, CAPACITY-1, lane % 9))
    events = events.replace(count=count, overflow=lane % 26 == 0,
                            apparent_switch_to=jnp.full_like(events.apparent_switch_to, -7))
    return state.replace(events=events)


def mechanic(state, lane, *, name, buffered):
    """Run a single mechanic on a mixture of enabled and disabled lanes."""
    player = lane % 2
    if name == 'core':
        return speculative_writes(state, lane, buffered=buffered)
    if name == 'residual':
        phase = lane % 13
        order = jnp.stack((player, 1-player))
        if buffered:
            return residuals._run_pending_hp_phase(state, phase, order)
        return jax.lax.cond(phase == residuals.ResidualHPPhase.BINDING_AND_SALT,
                            residuals._run_binding_and_salt_hp_phase,
                            residuals._run_two_holder_hp_phase, state, phase, order)
    if name == 'merge':
        return contact_events_compact(state, player, state.ability[1-player, 0], lane % 3 != 0,
                                      grouped=buffered)
    if name in ('compact', 'grouped') and buffered:
        return contact_events_compact(state, player, state.ability[1-player, 0], lane % 3 != 0,
                                      grouped=name == 'grouped')
    if name == 'cotton':
        return cotton_down(state, 1-player, lane % 3 != 0, buffered=buffered)
    return contact_events(state, player, state.ability[1-player, 0], lane % 3 != 0, buffered=buffered)


def speculative_writes(state, lane, *, buffered):
    """Model ordered writes before each hit rollback gate, including a real Fling release."""
    effects, delayed, ready = (lane & 4) != 0, (lane & 2) != 0, (lane & 1) != 0
    player = (lane // 8) % 2
    item = jnp.where(lane % 3 == 0, 0, state.active_field('item', player)[0])
    move = SimpleNamespace(flung_item=item[None])
    snapshots = []
    for index, gate in enumerate((effects, effects & ~delayed, effects & ~delayed & ready)):
        core = state.core() if buffered else state
        snapshots.append((jax.random.PRNGKey(index), core))
        if buffered:
            state = gate_events(state, gate)
        state = emit(state, EventKind.MOVE, player, detail=index+1)
        state = state.replace(turn_number=state.turn_number+1)
    if buffered:
        state = state.replace(events=state.events.history())
    commit = staged._finalize_hit_gated if buffered else staged._finalize_hit_original
    return commit(jax.random.PRNGKey(4), state, *snapshots, player, move, state.event_context,
                  delayed, effects, ready)


def rollback(state, lane, histories, *, buffered):
    """Use independent event operands at all gates and alternate Fling availability."""
    player = lane % 2
    item = jnp.where(lane % 3 == 0, 0, state.active_field('item', player)[0])
    move = SimpleNamespace(flung_item=item[None])
    commit = staged._finalize_hit_deferred_history if buffered else staged._finalize_hit_original
    snapshots = tuple((jax.random.PRNGKey(i), state.replace(events=h, turn_number=state.turn_number+i))
                      for i, h in enumerate(histories))
    return commit(jax.random.PRNGKey(4), state, *snapshots, player, move, state.event_context,
                  (lane & 2) != 0, (lane & 4) != 0, (lane & 1) != 0)


def flat_call(*leaves, tree, fn):
    """Avoid passing lowering placeholders through Move validation."""
    return tuple(jax.tree.leaves(jax.vmap(fn)(*jax.tree.unflatten(tree, leaves))))


def history_operations(hlo):
    """Count static optimized HLO with packed history or companion output shapes.

    Counts include computations inside fusions, so they are neither dynamic
    launches nor measured bytes. Equal-sized companion arrays can alias other
    shapes. Keep them separate from the distinctive packed rows.
    """
    shapes = {"rows": r"s32\[\d+,32,6\]", "companions": r"(?:s32|f32)\[\d+,32\]"}
    result = {}
    for name, shape in shapes.items():
        pattern = shape + r"(?:\{[^}]*\})? (select|copy|scatter|dynamic-update-slice)\("
        result[name] = dict(Counter(re.findall(pattern, hlo)))
    return result


def compare(name, args, repeats):
    """Check every output leaf before timing paired synchronized invocations."""
    base = rollback if name == 'rollback' else partial(mechanic, name=name)
    args, tree = jax.tree.flatten(args)
    results = []
    executables = []
    for buffered in (False, True):
        start = perf_counter()
        lower = jax.jit(partial(flat_call, tree=tree, fn=partial(base, buffered=buffered))).lower(*args)
        mid = perf_counter()
        exe = lower.compile()
        end = perf_counter()
        out = jax.block_until_ready(exe(*args))
        warm = perf_counter()
        if buffered:
            assert jax.tree.structure(out) == jax.tree.structure(expected)
            for x, y in zip(jax.tree.leaves(out), jax.tree.leaves(expected), strict=True):
                np.testing.assert_array_equal(x, y)
        else:
            expected = out
        hlo = exe.as_text()
        operations = history_operations(hlo)
        results.append(dict(buffered=buffered, lower_s=mid-start, build_s=end-mid, warmup_s=warm-end,
                            temp=exe.memory_analysis().temp_size_in_bytes, hlo_bytes=len(hlo),
                            selects=operations['rows'].get('select', 0), history_operations=operations,
                            samples_ms=[]))
        executables.append(exe)
    for i in range(repeats):
        for j in (i % 2, 1-i % 2):
            start = perf_counter()
            out = jax.block_until_ready(executables[j](*args))
            results[j]['samples_ms'].append(1000*(perf_counter()-start))
    for row in results:
        row['median_ms'] = float(np.median(row['samples_ms']))
    return results


def main():
    """Load an archived input once and reuse prepared arrays for both implementations."""
    parser = argparse.ArgumentParser()
    parser.add_argument('--width', type=int, default=2048)
    parser.add_argument('--repeats', type=int, default=30)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--cases', nargs='+', choices=('cotton', 'rollback', 'contact', 'compact',
                                                      'residual', 'core', 'grouped', 'merge'), default=('cotton', 'rollback', 'contact'))
    args = parser.parse_args()
    if args.width < 1 or args.repeats < 1:
        parser.error('Width and repeats must be positive')
    args.output.parent.mkdir(parents=True, exist_ok=True)
    if not PACKED_EVENTS or CAPACITY != 32:
        parser.error('Use packed 32 events')
    start = perf_counter()
    root = Path('.profiling/phase-six-c-parity/results/results/parity/capture/batch-00000')
    with (root/'parity-input.pickle').open('rb') as stream:
        original, _ = pickle.load(stream)
    lanes = jnp.arange(args.width, dtype=jnp.int32)
    state = jax.tree.map(lambda x: np.asarray(x)[np.arange(args.width) % len(x)], original.battle_with_writer())
    state = jax.jit(jax.vmap(prepare_lane))(state, lanes)
    histories = tuple(state.events.replace(data=state.events.data+i, count=state.events.count//i)
                      for i in (1, 2, 3))
    jax.block_until_ready((state, histories))
    report = dict(width=args.width, setup_s=perf_counter()-start, cache=jax.config.jax_compilation_cache_dir,
                  cache_enabled=jax.config.jax_enable_compilation_cache, jax=jax.__version__)
    report['device'] = jax.devices()[0].device_kind
    for name in args.cases:
        inputs = (state, lanes, histories) if name == 'rollback' else (state, lanes)
        report[name] = compare(name, inputs, args.repeats)
        report.update(wall_s=perf_counter()-start, peak_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
        args.output.write_text(json.dumps(report, indent=2))
        print(name, [r['median_ms'] for r in report[name]], flush=True)


if __name__ == '__main__':
    main()
