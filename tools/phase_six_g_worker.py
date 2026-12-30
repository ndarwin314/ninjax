"""Build one reusable pool of Phase 6G stage executables and validate fresh rollouts."""
from contextlib import contextmanager, ExitStack
import json
import os
from pathlib import Path
import sys
from time import perf_counter
from types import SimpleNamespace
from unittest.mock import patch

import jax
import numpy as np

from ninjax import ability_effects
from ninjax.battle import residuals
from ninjax.moves import multi_hit
from ninjax.records import pending
from ninjax.records.events import CAPACITY, PACKED_EVENTS, RECORD_EVENTS
from ninjax.side import item_effects
from tools import benchmark_staged_step as staged
from tools.staged import staged_event_donation as donation
from tools.event_rollout_common import parity_cache_stats
from tools.phase_six_a import Session, save_json, source_state
from tools.phase_six_e import Case, check_coverage
from tools.phase_six_e_monitor import Monitor
from tools.phase_six_e_worker import build_example, load_inputs
from tools.phase_six_f_worker import Trial
from tools.phase_six_g_commit import screen as commit_screen
from tools.phase_six_g_plan import DAMAGE, STATUS, VARIANTS, WIDTH, confirmation, stage_key
from tools.phase_six_runner import AbstractLeaf, Compiler, build_damage


BINDINGS = {
    'cotton': (pending, 'COTTON'),
    'contact16': (pending, 'CONTACT'),
    'contact': (ability_effects, '_CONTACT_COMPACT'),
    'grouped': (ability_effects, '_CONTACT_GROUPED'),
    'hits': (multi_hit, '_PENDING_HITS'),
    'finish': (residuals, '_PENDING_FINISH'),
    'rollback': (staged, 'EVENT_ROLLBACK'),
    'core': (staged, 'CORE_ROLLBACK'),
}


# Phase 6G predates the later production residual and item delta rewrites.
# These are fixed controls, rather than additional Phase 6G experimental arms.
LEGACY_BINDINGS = ((residuals, 'RESIDUAL_EVENT_DELTAS'),
                   (residuals, '_PENDING_HP_GROUPS'),
                   (item_effects, 'ITEM_EVENT_DELTAS'))


@contextmanager
def lowering_mode(variant):
    """Retrace nested JIT functions only during construction, never patch the oracle."""
    flags = VARIANTS[variant]
    with ExitStack() as stack:
        for flag, (module, attribute) in BINDINGS.items():
            stack.enter_context(patch.object(module, attribute, flag in flags))
        for module, attribute in LEGACY_BINDINGS:
            stack.enter_context(patch.object(module, attribute, False))
        staged.clean_frontend()
        try:
            yield
        finally:
            staged.clean_frontend()


def signature(tree, leaves):
    """Check static PyTree metadata, dimensions and dtypes before reusing a callable."""
    specs = [x.spec if isinstance(x, AbstractLeaf) else x for x in leaves]
    return tree, tuple((x.shape, str(x.dtype), getattr(x, 'weak_type', False)) for x in specs)


class Pool:
    """Share physical executables by stage dependencies, validating the flat ABI."""

    def __init__(self, compiler):
        """Allocate one pool per fixed worker configuration."""
        self.compiler = compiler
        self.stages = {}
        self.helpers = {}
        self.log = []
        self.variant = 'control'
        self.boundaries = {}
        self.reference = None
        self.checks = {}

    def check(self, output):
        """Compare every warmup lane's history, public views and key outside timing."""
        started = perf_counter()
        state, timestep, accepted = output
        values = jax.device_get((state.event_history, timestep.observation.transitions,
                                 jax.random.key_data(state.key), accepted))
        if np.any(values[0].overflow):
            raise RuntimeError('Unexpected packed event overflow during warmup')
        if self.variant == 'control':
            self.reference = values
        if jax.tree.structure(values) != jax.tree.structure(self.reference):
            raise ValueError('Warmup event schema differs from control')
        leaves = jax.tree.leaves(values)
        for idx, (actual, expected) in enumerate(zip(leaves, jax.tree.leaves(self.reference), strict=True)):
            label = f'{self.variant} warmup leaf {idx}'
            if actual.shape != expected.shape or actual.dtype != expected.dtype:
                raise ValueError(label)
            if np.issubdtype(actual.dtype, np.inexact):
                np.testing.assert_allclose(actual, expected, rtol=1e-5, atol=1e-6, err_msg=label)
            else:
                np.testing.assert_array_equal(actual, expected, err_msg=label)
        self.checks[self.variant] = dict(lanes=len(accepted), leaves=len(leaves),
                                         seconds=perf_counter()-started)

    def record(self, key, reused):
        """Keep the reuse audit independent of persistent compiler cache hits."""
        entry = dict(variant=self.variant, key=key, reused=reused)
        self.log.append(entry)
        return entry

    def helper(self, name, function, *example):
        """Share the A7 device module across core layouts and separately cache extraction."""
        key = stage_key(name, self.variant)
        if name.startswith("A7-") and ".device" in name:
            key = donation.stage_key(key, "damage")
        leaves, tree = jax.tree.flatten(example)
        abi = signature(tree, leaves)
        self.record(key, key in self.helpers)
        if key not in self.helpers:
            self.helpers[key] = abi, self.compiler(key, function, *example)
        previous, exe = self.helpers[key]
        if previous != abi:
            raise ValueError(f'Incompatible helper operands for {key}')
        return exe

    def lookup(self, name, tree, values):
        """Bypass lowering on a hit and directly construct A7 instead of unused A0."""
        key = stage_key(name, self.variant)
        if name in ("damage", "finish"):
            key = donation.stage_key(key, name)
        self.input_abi = signature(tree, values)
        row = self.record(key, key in self.stages)
        if key not in self.stages:
            if name != 'damage':
                return None
            example = tuple(AbstractLeaf(jax.ShapeDtypeStruct(x.shape, x.dtype)) for x in values)
            # A7 handles above-capacity continuations inside its own device module.
            run = build_damage('A7', DAMAGE, tree, example, None, self.helper)
            self.store(name, run, tree)
        previous, run, output_tree = self.stages[key]
        if previous != self.input_abi:
            raise ValueError(f'Incompatible stage operands for {key}')
        if name in ('prepare', 'setup_action'):
            self.boundaries[name] = output_tree
        return run, output_tree, row

    def store(self, name, run, output_tree):
        """Retain compiled functions and static metadata only, never example buffers."""
        key = stage_key(name, self.variant)
        if name in ("damage", "finish"):
            key = donation.stage_key(key, name)
        self.stages[key] = self.input_abi, run, output_tree


class EventSession(Session):
    """Use the A7 adapter already built at the ordinary damage boundary."""

    def prepare(self, config):
        """Verify that the bound stage is the requested A7 variant."""
        pool = self.options.stage_pool
        key = donation.stage_key(stage_key('damage', pool.variant), 'damage')
        if config != ('A7', DAMAGE) or dict(self.compiled[1])['damage'] is not pool.stages[key][1]:
            raise RuntimeError('Unexpected damage schedule')


def build_session(pool, variant, root, example, monitor):
    """Compile new stages, warm the assembled step and restore control globals."""
    pool.variant = variant
    directory = root / 'builds' / variant
    directory.mkdir(parents=True)
    options = SimpleNamespace(mode='validate', width=WIDTH, output=directory, status_capacity=STATUS,
                              stage_pool=pool, warmup_check=pool.check, a5_base='A2')
    session = EventSession(options, jax, pool.compiler)
    session.case = ('A7', DAMAGE)
    previous = [getattr(module, key) for module, key in BINDINGS.values()]
    with lowering_mode(variant):
        monitor.checkpoint('building', variant=variant, flags=VARIANTS[variant])
        session.factory(*example, directory / 'compile.json')
        monitor.checkpoint('stages_warmed', variant=variant)
    options.output = root
    if previous != [getattr(module, key) for module, key in BINDINGS.values()]:
        raise RuntimeError('Reference path must be unmodified between experiments')
    save_json(directory / 'build.json', dict(flags=VARIANTS[variant], warmup=session.warmup,
              parity=pool.checks[variant],
              build_seconds=session.compile_seconds, cache_events=session.baseline_cache_events,
              stages=[entry for entry in pool.log if entry['variant'] == variant]))
    return session


def measure(name, variant, sessions, monitor, bank, expected, seed, kind='complete'):
    """Use fresh game inputs and reject every unexpected overflow, including recovered ones."""
    trial = Trial(sessions[variant], monitor, Case(name, WIDTH), kind)
    row = trial.measure(bank, expected, seed)
    if row['replays']:
        raise RuntimeError(f'Unexpected event overflow in {name}')
    return dict(row, variant=variant, flags=VARIANTS[variant], status_capacity=STATUS, damage_capacity=DAMAGE)


def summarize(rows, target):
    """Use matched pair throughput ratios, excluding selection trials."""
    scores = []
    for pair in range(1, 4):
        rates = {r['variant']: r['decisions_per_second'] for r in rows if r['case'].startswith(f'pair-{pair}-')}
        if rates:
            scores.append(rates[target] / rates['control'] - 1)
    return dict(target=target, paired_gains=scores, median_gain=float(np.median(scores)) if scores else None,
                meets_threshold=len(scores) == 3 and min(scores) > 0 and float(np.median(scores)) >= .05)


def run(plan, root, sessions, monitor, bank, expected, seed):
    """Screen candidates first, confirm the fastest and profile only the final comparison."""
    rows = []
    inputs = sessions, monitor, bank, expected, seed
    for name, variant in plan['screen']:
        rows.append(measure(name, variant, *inputs))
        save_json(root / 'validated.json', rows)
    target = plan['target']
    if target == 'screen-winner':
        target = max((r for r in rows if r['variant'] != 'control'),
                     key=lambda r: r['decisions_per_second'])['variant']
    gaps = []
    if target:
        save_json(root / 'selection.json', dict(target=target, trials=confirmation(target)))
        for name, variant in confirmation(target):
            rows.append(measure(name, variant, *inputs))
            save_json(root / 'validated.json', rows)
    if plan['profile_iterations']:
        for variant in ('control', target):
            name = f'profile-{variant}'
            measure(name, variant, *inputs, kind='profile')
            trace = json.loads((root / 'traces' / name / 'trace-summary.json').read_text())
            limits = trace.get('limitations', {})
            if (not trace.get('devices') or not trace.get('kernels_by_name') or
                    limits.get('transfer_bytes_incomplete') or limits.get('no_transfers_seen')):
                gaps.append(name)
    if plan['donation_diagnostic']:
        monitor.checkpoint('isolated_donation')
        save_json(root / 'donation.json', [commit_screen(WIDTH, size, 30) for size in (1, 3, 16)])
    save_json(root / 'summary.json', dict(profiling_gaps=gaps, **summarize(rows, target)))


def main():
    """Validate local inputs and hold all compatible executables in one GPU process."""
    started = perf_counter()
    workspace, root = map(Path, sys.argv[1:3])
    plan = json.loads((root / 'plan.json').read_text())
    if (any(os.getenv(k) != v for k, v in plan['environment'].items()) or CAPACITY != 32
            or not PACKED_EVENTS or not RECORD_EVENTS or not jax.config.jax_enable_compilation_cache
            or Path(jax.config.jax_compilation_cache_dir) != workspace / 'cache/jax'
            or jax.default_backend() != 'gpu' or plan['width'] != WIDTH or plan['status_capacity'] != STATUS):
        raise RuntimeError('Unexpected Phase 6G runtime settings')
    monitor = Monitor(root).start()
    compiler = Compiler(checkpoint=monitor.checkpoint, fingerprints=True)
    pool = Pool(compiler)
    try:
        device = jax.devices()[0]
        monitor.checkpoint('runtime', device=device.device_kind, jax_version=jax.__version__,
                           platform=device.client.platform_version, flags=plan['environment'])
        source_state(root)
        bank, expected, seed = load_inputs(workspace, monitor)
        coverage = check_coverage(np.count_nonzero(expected, axis=1), Case('reference', WIDTH))
        save_json(root / 'coverage.json', coverage)
        setup = perf_counter() - started
        example = build_example(WIDTH, bank, seed, monitor)
        sessions = {}
        for variant, flags in plan['variants'].items():
            if list(VARIANTS[variant]) != flags:
                raise RuntimeError(f'Unexpected settings for {variant}')
            sessions[variant] = build_session(pool, variant, root, example, monitor)
            save_json(root / 'reuse.json', pool.log)
        pool.reference = None
        del example
        run(plan, root, sessions, monitor, bank, expected, seed)
    finally:
        compiler.close()
        monitor.stop()
        save_json(root / 'session.json', dict(wall_seconds=perf_counter()-started,
                  setup_seconds=locals().get('setup'), parity_cache=parity_cache_stats(),
                  helpers=compiler.report, cache_events=dict(compiler.events), stages=len(pool.stages)))


if __name__ == '__main__':
    main()
