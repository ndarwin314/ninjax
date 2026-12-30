# Tools by task

Run Python modules with `.venv/bin/python -m tools.<module>` from the
repository root. The command-line runners remain at the top level. Shared
stage implementations and JavaScript utilities are grouped below.

| Task | Start here |
| --- | --- |
| Inspect event writers | [Event site audit](audit_event_sites.py) and [history guide](../docs/event-history.md) |
| Check projected mechanics coverage | [Coverage audit](audit_random_battle_mechanics.py) and [pinned reference](../docs/mechanics/showdown-reference.md) |
| Record Showdown fixtures or generate teams | [Showdown utilities](showdown) and [fixture instructions](../unit_tests/fixtures/showdown/README.md) |
| Measure compilation and inspect HLO | [Compile benchmark](benchmark_compile.py), [profile runner](profile_compile.py), [HLO summary](summarize_hlo.py) |
| Measure execution and compare runs | [Execution benchmark](benchmark_execution.py), [comparison](compare_execution_benchmarks.py), [width sweep](benchmark_width_sweep.py) |
| Inspect profiler output | [Trace summaries](profiling), [graph updates](trace_graph_updates.py), [stage readbacks](trace_stage_readbacks.py), [Phase 6H audit](phase_six_h_audit.py) |
| Follow the staged step | [Stage definitions](benchmark_staged_step.py), [optimized schedule](benchmark_optimized_step.py), [candidate adapters](staged), [damage runner](phase_six_runner.py) |
| Study event capacity and recovery | [Rollout](event_rollout.py), [refill](event_refill.py), [recovery](event_recovery.py) |
| Prepare a GPU comparison | [Runpod runbook](../docs/runpod-test-preparation.md), [Phase 6G plan](phase_six_g_plan.py) and [launcher](run_phase_six_g.sh) |
| Reproduce a historical result | [Experiment index](../docs/experiments/README.md) and [benchmark tests](../unit_tests/benchmarks) |

## Local inspection

```bash
.venv/bin/python -m tools.audit_event_sites --help
.venv/bin/python -m tools.phase_six_g_plan --help
.venv/bin/python -m tools.phase_six_h_audit --help
```

Stage candidates are importable under `tools.staged`. For example,
`from tools.staged import staged_route_experiments` loads the compact
routing adapter. Both candidate registries resolve modules in that package.
Keep module names aligned with the gate matrix and saved candidate specs.

The phase runners share workers and packing scripts. For example, Phase 6G
uses the Phase 6E packaging code. Preserve historical controls and use the
matching source archive to replay a saved executable. Rebuild the source
overlay and hashes after a layout change.
