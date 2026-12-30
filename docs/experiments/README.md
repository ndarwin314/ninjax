# GPU and compilation experiments

Use the [handoff](../gpu-handoff.md) for current work and the
[Runpod runbook](../runpod-test-preparation.md) for new comparisons.
Historical commands and measurements retain the settings of each run.

## Phase 6

| Phase | Question and evidence |
| --- | --- |
| [6H](phase-six-h.md) | Which stages copy history, and what did local cleanup and donation change? |
| [6G](phase-six-g.md) | How do event buffers, rollback and grouped commits interact? |
| [6F plan](phase-six-f.md) and [results](phase-six-f-results.md) | Which changes to status, continuations and refill improved throughput? |
| [6E plan](phase-six-e.md) and [graph audit](phase-six-e-graph-audit.md) | Where do GPU time, idle periods, graph updates and transfers occur? |
| [6D](phase-six-d.md) | Compare catalogue widths and routing candidates on the same host. |
| [6C](phase-six-c.md) and [catalogue audit](shared-move-catalogue.md) | Check compact state representations against saved inputs. |
| [6A](phase-six-a.md) | Screen damage and secondary routes with matched replay. |

## Earlier measurements

- [GPU baselines and reproduction commands](gpu-baselines.md) cover the early
  screens through the Phase 6D comparison.
- [Phase 5](phase-five.md) covers continuous rollouts, refill and drain.
- [CUDA width sweep](cuda-width-sweep.md) records the image and throughput study.
- The [compilation archive](../compilation/README.md) and
  [execution measurements](../compilation/execution.md) are local artifacts.

## Staged runner studies

| Topic | Reports |
| --- | --- |
| Bottlenecks | [Code review](codebase-optimization-review.md), [stage targets](staged-step-optimization-targets.md) and [wall time by activity](staged-wall-time-by-activity.md) |
| Dispatch and gating | [Move pipeline](staged-move-pipeline-results.md), [gate matrix](staged-gate-matrix-results.md) and [compact dispatch](staged-compact-dispatch-events-results.md) |
| CUDA graphs | [Graph update source trace](graph-update-source-trace.md) |
