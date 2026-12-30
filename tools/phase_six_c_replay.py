"""Replay the same captured battle lanes under one Phase 6C representation."""
import argparse
import json
import os
import pickle
from pathlib import Path
from time import perf_counter
from types import SimpleNamespace

import jax
import jax.numpy as jnp

from ninjax.teams.catalogue_state import compact_battle, move_records
from ninjax.teams.move_catalogue import build_catalogue
from tools.phase_six_a import COMPACTION_FLAGS, Session
from tools.phase_six_c_parity import canonicalize_batched, compare, convert_legacy_batch, load, save
from tools.phase_six_runner import Compiler


def require_gpu():
    """Require a GPU for the pod replay workload."""
    if jax.devices()[0].platform != 'gpu':
        raise ValueError('The pod parity replay requires a GPU')


def _read_capture(snapshot_dir, batch):
    """Read a trusted legacy snapshot and normalize the active codec."""
    path = snapshot_dir / f'batch-{batch:05d}' / 'parity-input.pickle'
    with path.open('rb') as source:
        state, action = pickle.load(source)
    return convert_legacy_batch(state), action


def run(snapshot_dir, output, reference, captures):
    """Compile once and compare each captured input and A7 result."""
    require_gpu()
    output.mkdir(parents=True, exist_ok=False)
    compiler = Compiler()
    session = None
    reports = []
    catalogue = None
    start = perf_counter()
    try:
        if os.environ.get('NINJAX_SHARED_MOVE_CATALOGUE') == '1':
            # The compiled session must see the same row mapping at every capture.
            records = [record for batch in captures
                       for record in move_records(_read_capture(snapshot_dir, batch)[0].battle)]
            catalogue = build_catalogue(*records)
            del records
        for batch in captures:
            destination = output / f'batch-{batch:05d}'
            destination.mkdir()
            state, action = _read_capture(snapshot_dir, batch)
            if catalogue is not None:
                state = state.replace(battle=compact_battle(state.battle, catalogue))
            width = int(state.phase.shape[0])
            if session is None:
                options = SimpleNamespace(width=width, mode='screen', a5_base='A2', output=output)
                session = Session(options, jax, compiler)
                session.factory(state, action, destination / 'compile.json')
                session.prepare(('A7', 1024))
            elif width != session.options.width:
                raise ValueError('All parity snapshots must use the same lane count')
            accepted = jnp.ones(width, jnp.bool_)
            input_semantic = canonicalize_batched(state, action, accepted)
            result = jax.block_until_ready(session.step(state, action, config=('A7', 1024)))
            output_semantic = canonicalize_batched(*result)
            if reference is None:
                save(destination / 'input.pickle', input_semantic)
                save(destination / 'output.pickle', output_semantic)
                differences = {}
            else:
                expected = reference / f'batch-{batch:05d}'
                differences = {
                    'input': compare(load(expected / 'input.pickle'), input_semantic),
                    'output': compare(load(expected / 'output.pickle'), output_semantic),
                }
            report = {'batch': batch, 'lanes': width, 'input_leaves': len(input_semantic),
                      'output_leaves': len(output_semantic), 'differences': differences}
            (destination / 'parity.json').write_text(json.dumps(report, indent=2) + '\n')
            reports.append(report)
            if any(differences.values()):
                raise ValueError(f'Cross-representation parity failed at batch {batch}')
            del state, action, result, input_semantic, output_semantic
    finally:
        compiler.close()
        summary = {'elapsed_seconds': perf_counter() - start,
                   'control_stage_build_seconds': session.compile_seconds if session else None,
                   'catalogue_fingerprint': catalogue.fingerprint if catalogue else None,
                   'device': jax.devices()[0].device_kind,
                   'persistent_cache_enabled': bool(jax.config.jax_enable_compilation_cache),
                   'cache_dir': jax.config.jax_compilation_cache_dir,
                   'xla_flags': os.environ.get('XLA_FLAGS', ''),
                   'cache_events': dict(compiler.events), 'stages': compiler.report,
                   'environment': {key: os.environ.get(key, '0') for key in COMPACTION_FLAGS},
                   'batches': reports}
        (output / 'summary.json').write_text(json.dumps(summary, indent=2) + '\n')


def main():
    """Run a candidate against baseline semantic snapshots."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--snapshots', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--reference', type=Path)
    parser.add_argument('--capture', type=int, nargs='+', default=[0, 80, 250])
    args = parser.parse_args()
    run(args.snapshots, args.output, args.reference, args.capture)


if __name__ == '__main__':
    main()
