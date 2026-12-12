# Ninjax documentation

| Guide | Use it to find |
| --- | --- |
| [Requirements](requirements.md) | Battle contract, supported scope, and validation expectations |
| [Architecture](architecture.md) | Entry points, state ownership, and component documentation |
| [Tasks](tasks.md) | Prioritized mechanics and validation work |
| [Compilation results](compilation/README.md) | Historical measurements, raw JSON reports, and reproduction commands |
| [Execution benchmark](compilation/execution.md) | GPU throughput, utilization, and branch measurements |
| [ROCm GPU access](rocm-gpu-access.md) | Diagnose device access and verify GPU execution |
| [Staged step optimization targets](staged-step-optimization-targets.md) | Candidate stage merges, batch-wide gates, and replay checks |
| [Staged gate audit and benchmark](staged-gate-matrix-results.md) | Gate screening, selection, and combined GPU replay |
| [Codebase optimization review](codebase-optimization-review.md) | Ranked targets and measured unchanged output leaves |
| [Compact dispatch and grouped condition events](staged-compact-dispatch-events-results.md) | Width-eight stage and full-step comparisons |
| [Width-eight wall time by activity](staged-wall-time-by-activity.md) | Stage wall time, GPU kernel time, throughput, and compilation |
| [Graph update source trace](graph-update-source-trace.md) | Graph node attribution for attempt/routing and damage |

[Mechanics progress](mechanics/curated-mechanics-progress.md) records implemented
batches and past validation. The [Gen 9 coverage report](mechanics/gen9-random-coverage.json)
tracks catalogue projection against the pinned reference. The
[move](mechanics/remaining-move-design.md),
[ability](mechanics/remaining-ability-design.md) and
[held-item](mechanics/remaining-item-design.md) design guides track the
remaining implementation and validation work. The
[prototype decisions](decisions/prototype-decisions.md) record the original
milestone discussion.

See the [project README](../README.md) for runnable examples and
[AGENTS.md](../AGENTS.md) for contributor instructions.
