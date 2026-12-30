"""Phase 6G experiment selection, rollback integration and executable reuse."""
import json
from types import SimpleNamespace

import jax
import jax.numpy as jnp
import pytest

from tools import benchmark_staged_step as staged
from tools import phase_six_g_plan as plan
from tools import phase_six_g_worker as worker
from tools import phase_six_runner as runner
from tools.staged import staged_forced_switch_gate_candidate as forced


def test_full_plan(tmp_path):
    """Cover every independent switch and valid combinations with full trials."""
    spec = plan.make_plan(tmp_path, 'all')
    assert (spec['games'], spec['decisions'], spec['width']) == (98304, 5742940, 65536)
    assert spec['full_trials'] == 23 and len(spec['pairs']) == 6
    assert spec['screen'][0][1] == spec['screen'][-1][1] == 'control'
    assert {v for _, v in spec['screen']} == set(plan.VARIANTS)
    assert set(worker.BINDINGS) == set(plan.SWITCHES)
    assert all((flag,) in plan.VARIANTS.values() for flag in worker.BINDINGS)
    for flags in plan.VARIANTS.values():
        assert len(set(flags) & {'contact', 'contact16', 'grouped'}) <= 1
        assert len(set(flags) & {'core', 'rollback'}) <= 1
    assert plan.make_plan(tmp_path, 'confirm')['full_trials'] == 6
    assert not plan.make_plan(tmp_path, 'screen')['profile_iterations']
    assert plan.make_plan(tmp_path, 'profile')['profile_iterations'] == [30, 31]


def test_selection_and_confirmation(monkeypatch, tmp_path):
    """Choose by screen throughput, hold confirmation apart, and trace two cases."""
    calls = []

    def measure(name, variant, *args, kind='complete'):
        """Supply deterministic rates and realistic profile summaries."""
        calls.append((name, variant, kind))
        if kind == 'profile':
            path = tmp_path/'traces'/name
            path.mkdir(parents=True)
            (path/'trace-summary.json').write_text('{"devices":[1],"kernels_by_name":{"x":1}}')
        return dict(case=name, variant=variant, decisions_per_second=110 if variant == 'full' else 100)

    monkeypatch.setattr(worker, 'measure', measure)
    monkeypatch.setattr(worker, 'commit_screen', lambda *args: {})
    spec = plan.make_plan(tmp_path, 'all')
    worker.run(spec, tmp_path, {}, SimpleNamespace(checkpoint=lambda *a: None), None, None, 904200)
    summary = json.loads((tmp_path/'summary.json').read_text())
    assert summary['target'] == 'full' and summary['meets_threshold']
    assert [r[1] for r in calls[-8:-2]] == ['control', 'full', 'full', 'control', 'control', 'full']
    assert [r[2] for r in calls].count('profile') == 2
    assert len(json.loads((tmp_path/'validated.json').read_text())) == 23


def test_bindings_and_finalizer(monkeypatch):
    """The optimized gate must call the same G5/G8 helper as the scalar stage."""
    monkeypatch.setattr(staged, 'clean_frontend', lambda: None)
    original = [getattr(m, a) for m, a in worker.BINDINGS.values()]
    for variant, flags in plan.VARIANTS.items():
        with worker.lowering_mode(variant):
            assert {k for k, (m, a) in worker.BINDINGS.items() if getattr(m, a)} == set(flags)
            expected = (staged._finalize_hit_gated if 'core' in flags else
                        staged._finalize_hit_deferred_history if 'rollback' in flags else
                        staged._finalize_hit_original)
            assert staged.hit_commit() is expected
    assert original == [getattr(m, a) for m, a in worker.BINDINGS.values()]
    monkeypatch.setattr(staged, 'hit_commit', lambda: lambda *args: args[:2])
    move = SimpleNamespace(identifier=[0])
    route = (None, None, None, 0, None, None, jnp.bool_(False), jnp.bool_(False), jnp.bool_(False), (move, 0, 0, 0, False, False))
    with jax.disable_jit():
        assert forced._finish_lane(route, 1, 2) == (1, 2)


def test_reuse_stage_and_guard_shape():
    """Run a real compiled stage twice without a second lower or build."""
    pool = worker.Pool(None)
    opts = SimpleNamespace(mapping='vmap', output=None)
    values = jnp.arange(4)

    def validate(x):
        """Add a recognizable value inside the pooled executable."""
        return x + 3

    def build():
        """Compile or reuse a stage independent of event switches."""
        groups, _ = staged.compile_stages(((validate,),), options=opts, report={'stages': {}},
                                          arguments=values, stage_pool=pool)
        return groups[0][0][1]

    first = build()
    pool.variant = 'full'
    assert build() is first
    assert first(values)[0].tolist() == [3, 4, 5, 6]
    with pytest.raises(ValueError, match='Incompatible'):
        pool.lookup('validate', jax.tree.structure(values), (jnp.arange(5),))


def test_damage_reuse_across_core_abi(monkeypatch):
    """Keep distinct unpackers while reusing one actual flat device executable."""
    monkeypatch.setattr(runner, 'device_continuation', lambda route, eligible, **kw: route[:2])
    compiler = runner.Compiler(fingerprints=True)
    pool = worker.Pool(compiler)
    x = jnp.arange(4)
    try:
        for variant in ('control', 'core', 'finish', 'cotton'):
            pool.variant = variant
            snapshot = None if variant == 'core' else x
            hit = (x, x, x, x, x, x)
            route = (snapshot, snapshot, snapshot, x, x, x, x, x, x, hit)
            leaves, tree = jax.tree.flatten(((snapshot, route), x, x))
            run, output, _ = pool.lookup('damage', tree, leaves)
            result = run(*leaves)
            assert len(result) == output.num_leaves
            assert result[-1].tolist() == x.tolist()
        assert set(compiler.report) == {'route-operands.base', 'route-operands.core',
                                        'A7-1024.device.base', 'A7-1024.device.cotton'}
    finally:
        compiler.close()


def test_full_width_payload_check():
    """A changed event away from lane zero must fail even at identical counts."""
    pool = worker.Pool(None)
    events = worker.staged.EventBuffer.empty()
    batched = jax.tree.map(lambda x: jnp.stack([x, x]), events)
    state = SimpleNamespace(battle=SimpleNamespace(events=batched), key=jax.random.split(jax.random.key(4)))
    timestep = SimpleNamespace(observation=SimpleNamespace(transitions=batched))
    output = (state, timestep, jnp.ones(2, dtype=jnp.int32))
    pool.check(output)
    pool.variant = 'full'
    pool.check(output)
    assert pool.checks['full']['lanes'] == 2
    state.battle.events = batched.replace(data=batched.data.at[1, 0, 0].set(1))
    with pytest.raises(AssertionError, match='warmup'):
        pool.check(output)
