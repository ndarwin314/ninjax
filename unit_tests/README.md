# Test guide

Run from the repository root with the project environment. Pytest discovers
the subject directories recursively. Shared configuration, cache settings
and opt-in markers live in [conftest.py](conftest.py).

| Directory | Coverage |
| --- | --- |
| [battle](battle) | Actions, state, event visibility, turn order, switching and transformations |
| [moves](moves) | Move behavior, prerequisites, status, protection and called moves |
| [damage](damage) | Power, effectiveness, hit sequences, secondary effects and damage outcomes |
| [abilities](abilities) | Ability triggers, bypass, suppression and interactions |
| [items](items) | Item use, mutation, theft and held effects |
| [data](data) | Catalogue, import boundaries, move wiring and tree utilities |
| [reference](reference) | Showdown comparisons, curated cases and recorded probes |
| [fixtures](fixtures/showdown/README.md) | Pinned reference inputs and recording instructions |
| [benchmarks](benchmarks) | Runner defaults, replay, stage reuse, compilation and telemetry |
| [batched](batched) | Opt-in vmap, scan, gate and lane parity cases |

## Common runs

```bash
.venv/bin/python -m pytest -q unit_tests/abilities
.venv/bin/python -m pytest -q unit_tests/benchmarks/test_phase_six_g_plan.py
.venv/bin/python -m pytest --run-jit unit_tests/battle
.venv/bin/python -m pytest --run-batched unit_tests/batched
.venv/bin/python -m pytest --collect-only --run-jit --run-batched -q
```

Ordinary mechanics tests use JIT. The `--run-jit` option adds expensive
compiled integration cases. Batched tests require `--run-batched`.
Use `--jax-compile-mode production` to check production CPU compiler defaults.
Keep concurrent test memory under 8 GB. See [contributor instructions](../AGENTS.md).

For an older command, locate the same filename under its subject directory.
For example, `find unit_tests -name test_multi_hit.py` locates the damage suite.
