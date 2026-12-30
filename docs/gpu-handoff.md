# GPU optimization handoff

## Resume here

For the architecture migration, start with the [event-history refactor handoff](event-refactor-handoff.md).

The latest local work is the [Phase 6H copy and selection audit](experiments/phase-six-h.md).
Use the [event-history guide](event-history.md) to choose an optimization
and its [source index](event-history-sites.md) to find the affected branches.
Start with damage reactions or end-of-turn callbacks. Protect the original
inputs for overflow replay and compare every output leaf.

The core rollback path and bounded residual and item writers have local
parity coverage. The complete A7 donation executable exceeded the local
compilation memory guard. Keep donation opt-in. The
[Phase 6G controls](experiments/phase-six-g.md) deliberately pin historical
settings, so verify which path a new benchmark actually compiles.

## Running a comparison

Use the [operating defaults](runpod-test-preparation.md#operating-defaults-after-phase-6a)
and the [package and confirmation procedure](runpod-test-preparation.md#current-package-and-confirmation).
Routine validation covers all 98,304 reference games at width 65,536.
Reuse unchanged compiled stages. Report setup, compilation or cache load,
warmup, steady accepted decisions per second and complete time through drain.
Count recovered decisions once.

## Evidence

| Question | Where to look |
| --- | --- |
| What do the earlier catalogue, memory and width comparisons show? | [Baseline measurements](experiments/gpu-baselines.md) and [Phase 6D](experiments/phase-six-d.md) |
| Where are the kernel, transfer and CUDA graph findings? | [Phase 6E graph audit](experiments/phase-six-e-graph-audit.md) |
| Why use compact status? | [Phase 6F results](experiments/phase-six-f-results.md) |
| Which event optimizations were measured on GPU? | [Phase 6G experiments](experiments/phase-six-g.md) and [Phase 6H stage attribution](experiments/phase-six-h.md#stage-attribution) |
| How do I reproduce an earlier run? | [Historical artifact paths and commands](experiments/gpu-baselines.md#reproduction-settings-and-evidence) and [experiment index](experiments/README.md) |
