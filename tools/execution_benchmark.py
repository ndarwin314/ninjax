"""Workloads and measurements for the execution benchmark launcher."""
from collections import Counter
from functools import partial
import math
import os
import re
import statistics
import time

import jax
import jax.numpy as jnp
import numpy as np

from ninjax.battle.environment import Battle
from ninjax.battle.types import Phase
from ninjax.prototype import random_actions
from ninjax.records.hits import HitOutcome
from ninjax.teams.construction import make_move
from ninjax.teams.curated import load_sets, make_item_pool, sample_teams
from ninjax.tree import stack
from tools.benchmark_branches import BranchReplay, static_branch_report, summarize_steps
from tools.benchmark_gpu_telemetry import GpuTelemetry
from tools.compile_profile import component_result, graph_counts


def _fixture(target, teams, seed, scenario):
    """Build one legal public decision or a dynamic component input."""
    move_name = {
        'status_move': 'Calm Mind',
        'before_move': 'Tackle',
    }.get(target, 'Population Bomb' if scenario == 'multi' else 'Tackle')
    move = make_move(move_name)
    moves = jax.tree.map(lambda bank, value: bank.at[0, 0, 0].set(value), teams.moves, move)
    env = Battle(teams.replace(moves=moves))
    state, first = env.reset(jax.random.key(seed))
    mask = first.extras['legal_action_mask']
    if scenario == 'replacement':
        team = state.battle.team
        hp = team.current_hp.at[0, 0, 0].set(0)
        state = state.replace(battle=state.battle.replace(team=team.replace(current_hp=hp)),
                              phase=jnp.int32(Phase.REPLACEMENT), acting_player_mask=jnp.array([True, False]))
        mask = env.legal_action_mask(state)
        choices = [9, 14]
    else:
        choices = [9, 0] if scenario == 'switch' else [0, 0]
    action = jnp.array(choices, jnp.int32)
    if target == 'step' and not bool(jnp.all(mask[jnp.arange(2), action])):
        raise ValueError(f'Illegal initial decisions for scenario {scenario}: {action.tolist()}')
    return state, action


def _cases(options):
    """Create a reproducible scenario bank with varied actors and PRNG keys."""
    pool, _ = make_item_pool(load_sets(), abilities=True)
    teams, _ = sample_teams(jax.random.fold_in(jax.random.key(0), 0), pool)
    if options.workload == 'mixed':
        scenarios = ('single', 'multi', 'switch', 'replacement') if options.target == 'step' else ('single', 'multi')
    else:
        scenarios = (options.workload,)
    fixtures = [_fixture(options.target, teams, 7 + i, scenario) for i, scenario in enumerate(scenarios)]
    return scenarios, fixtures


def _rollout_step(env, carry, ignored):
    """Advance one decision and select the next legal action for the scan."""
    current, action = carry
    active = current.phase != Phase.TERMINAL
    state, timestep = env.step(current, action)
    next_action = random_actions(jax.random.fold_in(state.key, 1), timestep.extras['legal_action_mask'])
    return (state, next_action), (timestep, active & ~timestep.extras['invalid_action'])


def _one(state, action, *, target, env, horizon):
    """Return full step/component output and the number of active decisions."""
    if horizon > 1:
        (state, _), (timesteps, accepted) = jax.lax.scan(
            partial(_rollout_step, env), (state, action), None, length=horizon)
        return (state, timesteps), accepted.sum(dtype=jnp.int32)
    result = component_result(target, env, state, action)
    count = jnp.int32(1)
    if target == 'step':
        count = ((state.phase != Phase.TERMINAL) & ~result[1].extras['invalid_action']).astype(jnp.int32)
    return result, count


def _map_one(args, *, one):
    """Keep the scalar branch predicates inside the sequential batch map."""
    return one(*args)


def _mapped(one, layout, *args):
    """Apply the configured batch transform."""
    if layout == 'vmap':
        return jax.vmap(one)(*args)
    if layout == 'map':
        return jax.lax.map(partial(_map_one, one=one), args)
    return one(*args)


def _flattened(operation, in_tree, *leaves):
    """Unflatten runtime arguments inside tracing and keep the work count last."""
    output, count = operation(*jax.tree.unflatten(in_tree, leaves))
    return (*jax.tree.leaves(output), count)


def _latency(values):
    """Summarize synchronized host-to-result latencies in milliseconds."""
    values = sorted(value * 1_000 for value in values)
    return dict(min=values[0], mean=statistics.fmean(values), p50=values[math.ceil(.5 * len(values)) - 1],
                p95=values[math.ceil(.95 * len(values)) - 1], max=values[-1], samples=len(values))


def _throughput(invoke, seconds, inflight):
    """Queue independent calls and wait for every result once per window."""
    windows = []
    start = time.perf_counter()
    while not windows or time.perf_counter() - start < seconds:
        begin = time.perf_counter()
        outputs = [invoke() for _ in range(inflight)]
        jax.block_until_ready(outputs)
        windows.append(time.perf_counter() - begin)
        del outputs
    return windows, time.perf_counter() - start


def _profile_execution(invoke, directory, invocations):
    """Export a separate warmed trace for runtime attribution."""
    options = jax.profiler.ProfileOptions()
    options.python_tracer_level = 0
    with jax.profiler.trace(str(directory), create_perfetto_trace=True, profiler_options=options):
        for _ in range(invocations):
            with jax.profiler.TraceAnnotation('ninjax.warmed_invocation'):
                jax.block_until_ready(invoke())


def _instrumentation(lowered, compiled):
    """Collect compiler estimates and static lowered control operations."""
    ir = lowered.as_text()
    ops = Counter(re.findall(r'stablehlo\.(case|while|select)\b', ir))
    summary = dict(stablehlo_bytes=len(ir.encode()), stablehlo_ops={name: ops[name] for name in ('case', 'while', 'select')})
    if compiled is not None:
        memory = compiled.memory_analysis()
        if memory is not None:
            fields = ('argument_size_in_bytes', 'output_size_in_bytes', 'temp_size_in_bytes',
                      'alias_size_in_bytes', 'generated_code_size_in_bytes')
            summary['compiler_memory_estimate'] = {name: getattr(memory, name) for name in fields}
        summary['compiler_cost_estimate'] = compiled.cost_analysis()
    return summary


def _branches(options, result, scenarios, fixtures, report_phase):
    """Replay independent scalar lanes on CPU outside all measured regions."""
    cpu = jax.devices('cpu')[0]
    with jax.default_device(cpu):
        fixtures = jax.device_put(fixtures, cpu)
        flat, tree = jax.tree.flatten(fixtures[0])
        state_tree = jax.tree.structure(fixtures[0][0])
        kernel = partial(_one, target=options.target, env=Battle(), horizon=1)
        function = partial(_flattened, kernel, tree)
        traced = jax.jit(function).trace(*flat)
        result['scalar_branch_sites'] = static_branch_report(traced.jaxpr)
        replay = BranchReplay(traced.jaxpr)
        report_phase(result, options.output, 'branch_sites_traced')
        lanes = list(fixtures)
        reports = []
        samples = []
        for number in range(options.branch_samples):
            lane = number % len(lanes)
            state, action = lanes[lane]
            outputs, report = replay.evaluate(*jax.tree.leaves((state, action)))
            reports.append(report)
            sample = dict(scenario=scenarios[lane], decisions=report['decisions'],
                          loop_iterations=report['loop_iterations'])
            if options.target == 'step':
                next_state = jax.tree.unflatten(state_tree, outputs[:state_tree.num_leaves])
                sample.update(turn=int(state.turn), phase=int(state.phase), actions=action.tolist(),
                              next_phase=int(next_state.phase))
                if next_state.phase != Phase.TERMINAL:
                    next_action = random_actions(jax.random.fold_in(next_state.key, 1), Battle().legal_action_mask(next_state))
                    lanes[lane] = next_state, next_action
                else:
                    lanes[lane] = fixtures[lane]
            else:
                lanes[lane] = state.replace(key=jax.random.fold_in(state.key, 1)), action
            samples.append(sample)
            result['scalar_branch_samples'] = samples
            report_phase(result, options.output, 'branch_sample_complete')
        result['scalar_branch_summary'] = summarize_steps(reports)
        result['scalar_branch_summary']['scope'] = 'scalar Jaxpr cond/switch and while predicates per step or component call'


def _hit_counts(target, fixtures, outputs):
    """Read the actual successful hits per lane from the untimed warm result."""
    if target not in ('hit', 'multi_hit'):
        return None
    fields, _ = jax.tree.flatten_with_path(fixtures[0][0].battle)
    record_path = (jax.tree_util.GetAttrKey('hit_results'), jax.tree_util.GetAttrKey('data'))
    index = next(i for i, (path, _) in enumerate(fields) if path == record_path)
    records = np.asarray(outputs[index + 1])  # The PRNG key precedes the battle.
    return np.sum(records[..., 4] == HitOutcome.HIT, axis=-1).reshape(-1).tolist()


def benchmark(options, result, report_phase):
    """Prepare and time one configuration, optionally tracing branches and kernels."""
    devices = jax.local_devices(backend=None if options.backend == 'auto' else options.backend)
    if options.device_index >= len(devices):
        raise ValueError(f'Only {len(devices)} matching JAX device(s) available')
    device = devices[options.device_index]
    result.update(jax_version=jax.__version__, device=str(device), device_kind=device.device_kind,
                  backend=device.platform, platform_version=device.client.platform_version,
                  affinity=sorted(os.sched_getaffinity(0)), xla_flags=os.environ.get('XLA_FLAGS', ''),
                  hsa_override_gfx_version=os.environ.get('HSA_OVERRIDE_GFX_VERSION'),
                  persistent_cache_enabled=bool(jax.config.jax_enable_compilation_cache))
    gpu = device.platform in ('gpu', 'cuda', 'rocm')
    try:
        fixture_device = jax.local_devices(backend='cpu')[0]
    except RuntimeError:
        fixture_device = device
    start = time.perf_counter()
    with jax.default_device(fixture_device):
        scenarios, fixtures = _cases(options)
        lanes = [fixtures[i % len(fixtures)] for i in range(options.batch_size)]
        arguments = lanes[0] if options.mapping == 'scalar' else stack(lanes)
    result['scenario_cycle'] = scenarios
    result['batch_scenarios'] = dict(Counter(scenarios[i % len(fixtures)] for i in range(options.batch_size)))
    result['fixture_device'] = str(fixture_device)
    with jax.default_device(device):
        values, tree = jax.tree.flatten(jax.device_put(arguments, device))
        kernel = partial(_one, target=options.target, env=Battle(), horizon=options.horizon)
        operation = partial(_mapped, kernel, options.mapping)
        function = partial(_flattened, operation, tree)
        jax.block_until_ready(values)
        result['fixture_seconds'] = time.perf_counter() - start
        report_phase(result, options.output, 'fixture_ready')
        start = time.perf_counter()
        traced = jax.jit(function).trace(*values)
        result['trace_seconds'] = time.perf_counter() - start
        result['transformed_jaxpr'] = graph_counts(traced.jaxpr)
        result['transformed_branch_sites'] = static_branch_report(traced.jaxpr)
        report_phase(result, options.output, 'traced')
        if options.stage != 'trace':
            start = time.perf_counter()
            lowered = traced.lower()
            result['lower_seconds'] = time.perf_counter() - start
            result.update(_instrumentation(lowered, None))
            report_phase(result, options.output, 'lowered')
        if options.stage in ('compile', 'run'):
            start = time.perf_counter()
            compiled = lowered.compile()
            result['backend_compile_seconds'] = time.perf_counter() - start
            result.update(_instrumentation(lowered, compiled))
            report_phase(result, options.output, 'compiled')
        if options.stage == 'run':
            invoke = partial(compiled, *values)
            warm = jax.block_until_ready(invoke())
            work = int(jnp.sum(warm[-1]))
            hits = _hit_counts(options.target, fixtures, warm)
            if hits is not None:
                result['successful_hits_per_lane'] = hits
            timings = []
            for _ in range(options.latency_samples):
                start = time.perf_counter()
                jax.block_until_ready(invoke())
                timings.append(time.perf_counter() - start)
            result['synchronized_latency_ms'] = _latency(timings)
            if gpu:
                vendor = 'amd' if 'rocm' in device.client.platform_version.lower() or device.platform == 'rocm' else 'nvidia'
                telemetry = GpuTelemetry(backend=vendor, device_index=options.device_index,
                    pci_bus_id=options.gpu_pci_id, interval_seconds=options.telemetry_interval)
                telemetry.start()
            try:
                windows, elapsed = _throughput(invoke, options.seconds, options.inflight)
            finally:
                result['gpu_telemetry'] = telemetry.stop() if gpu else None
            calls = len(windows) * options.inflight
            result['throughput'] = dict(work_unit='battle_decision' if options.target == 'step' else 'component_call',
                active_units_per_invocation=work, scheduled_units_per_invocation=options.batch_size * options.horizon,
                invocations=calls, elapsed_seconds=elapsed, invocations_per_second=calls / elapsed,
                work_units_per_second=calls * work / elapsed, window_latency_ms=_latency(windows))
            if gpu:
                stats = device.memory_stats() or {}
                result['jax_allocator_bytes'] = {name: stats[name] for name in (
                    'bytes_in_use', 'peak_bytes_in_use', 'pool_bytes', 'peak_pool_bytes', 'bytes_limit') if name in stats}
            report_phase(result, options.output, 'timed')
            if options.profile_dir:
                _profile_execution(invoke, options.profile_dir, options.profile_invocations)
                result['profile_dir'] = str(options.profile_dir)
                report_phase(result, options.output, 'profiled')
    if options.branch_samples:
        _branches(options, result, scenarios, fixtures, report_phase)
