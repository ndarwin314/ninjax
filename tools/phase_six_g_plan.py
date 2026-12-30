"""Preview or execute the Phase 6G full-reference event experiment."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
from time import perf_counter

from tools.phase_six_a import save_json
from tools.phase_six_e import DECISIONS, GAMES, environment


WIDTH = 65_536
STATUS = 16_384
DAMAGE = 1024
PHASES = ('all', 'screen', 'confirm', 'profile')
DEFAULT_PAIR = 'cotton-contact'
SWITCHES = {
    'cotton': 'PENDING_COTTON', 'contact16': 'PENDING_CONTACT',
    'contact': 'PENDING_CONTACT_COMPACT', 'grouped': 'PENDING_CONTACT_GROUPED',
    'rollback': 'EVENT_ROLLBACK', 'finish': 'PENDING_FINISH',
    'hits': 'PENDING_HITS', 'core': 'CORE_ROLLBACK',
}
VARIANTS = {
    'control': (),
    **{key: (key,) for key in SWITCHES},
    DEFAULT_PAIR: ('cotton', 'contact'),
    'cotton-grouped': ('cotton', 'grouped'),
    'damage-stack': ('cotton', 'contact', 'hits'),
    'contact-rollback': ('cotton', 'contact', 'rollback'),
    'contact-finish': ('cotton', 'contact', 'finish'),
    'contact-core': ('cotton', 'contact', 'core'),
    'full': ('cotton', 'contact', 'hits', 'finish', 'core'),
}
DAMAGE_FLAGS = ('cotton', 'contact16', 'contact', 'grouped', 'hits')


def stage_key(name, variant):
    """Identify the executable's dependencies in the fixed G schedule."""
    flags = VARIANTS[variant]
    dependencies = {
        'validate': (), 'prepare': (), 'setup_action': (), 'attempt_route': ('core',),
        'damage': (*DAMAGE_FLAGS, 'core'), 'route-operands': ('core',),
        'A7-1024.device': DAMAGE_FLAGS, 'status': ('core',),
        'finalize_hit': ('core', 'rollback'), 'finalize_move': ('core',),
        'dispatch_other': (), 'retire_action': (), 'finish': ('finish',), 'observe': (),
    }
    return name + '.' + ('-'.join(f for f in dependencies[name] if f in flags) or 'base')


def confirmation(candidate):
    """Alternate matched controls, starting with the candidate in the second pair."""
    rows = []
    for pair in range(1, 4):
        order = ('control', candidate)
        for variant in order if pair % 2 else reversed(order):
            rows.append((f'pair-{pair}-{variant}', variant))
    return rows


def make_plan(workspace, phase, candidate=DEFAULT_PAIR):
    """Freeze workload, trace scope and experiment order before JAX initialization."""
    if phase not in PHASES or candidate not in VARIANTS or candidate == 'control':
        raise ValueError('Invalid experiment selection')
    screening = phase in ('screen', 'all')
    screen = [(f'screen-{v}', v) for v in VARIANTS] + [('screen-repeat', 'control')] if screening else []
    target = 'screen-winner' if phase == 'all' else candidate
    pairs = confirmation(target) if phase != 'screen' else []
    flags = environment(workspace)
    flags.update({'NINJAX_BENCH_' + key: '0' for key in SWITCHES.values()})
    return dict(phase=phase, width=WIDTH, workers=1, games=GAMES, decisions=DECISIONS,
                seed=904200, status_capacity=STATUS, damage_capacity=DAMAGE,
                environment=flags, variants=VARIANTS if screening else {v: VARIANTS[v] for v in ('control', candidate)},
                screen=screen, pairs=pairs, target=target if pairs else None,
                profile_iterations=[30, 31] if phase in ('all', 'profile') else [],
                full_trials=len(screen) + len(pairs), donation_diagnostic=screening)


def main():
    """Run the worker only on explicit execution and require its validated results."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--workspace', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--phase', choices=PHASES, default='all')
    parser.add_argument('--execute', action='store_true')
    args = parser.parse_args()
    workspace, output = args.workspace.resolve(), args.output.resolve()
    plan = make_plan(workspace, args.phase, os.environ.get('NINJAX_PHASE6G_TARGET', DEFAULT_PAIR))
    print(json.dumps(plan, indent=2), flush=True)
    if not args.execute:
        return
    started = perf_counter()
    output.mkdir(parents=True, exist_ok=False)
    save_json(output / 'plan.json', plan)
    subprocess.run([sys.executable, '-u', '-m', 'tools.phase_six_g_worker', str(workspace), str(output)],
                   env={**os.environ, **plan['environment']}, check=True)
    rows = json.loads((output / 'validated.json').read_text())
    summary = json.loads((output / 'summary.json').read_text())
    expected = plan['screen'] + (confirmation(summary['target']) if plan['pairs'] else [])
    if ([(r['case'], r['variant']) for r in rows] != expected or
            any(r['decisions'] != DECISIONS or r['replays'] or r['window'] != 'complete' for r in rows)):
        raise RuntimeError('Incomplete Phase 6G results or unexpected event overflow')
    save_json(output / 'complete.json', dict(windows=len(rows), wall_seconds=perf_counter()-started, **summary))


if __name__ == '__main__':
    main()
