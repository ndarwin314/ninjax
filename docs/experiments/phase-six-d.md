# Phase 6D GPU test preparation

The local package is under
`.profiling/phase-six-d-prep-H5CXLY/`. Its `transfer/` directory contains the
archives and SHA-256 manifest for the pod. The parent directory holds the
source inventories, dry-run plans, reference coverage simulation and CPU test
log. The image and large inputs are symlinked to the preserved local
artifacts. Transfer their contents under the listed names.

## 6D.1 · Same-host routing regression

The historical overlay matches all 159 recorded `ninjax/` and `tools/`
files from the original 6C routing result. The current overlay matches all
162 from the catalogue result after its validation fix. Each launches from
its own clean source root. The prepared overlay contains the 6D.2 and 6D.3
changes and has a separate inventory.

On one RTX 4090, run sampled parity at batches 0, 80 and 250 first. Compare
historical routing to current routing, then current routing to catalogue.
The timings run historical routing, current routing, current routing with
catalogue, and historical routing again. Each process reuses the same
compiled stages for packed-32 A0 and A7-1024 at width 16,384. Each case has
160 fully occupied batches and a separate complete run of the original
98,304-game suite. Include the repeat when interpreting time differences.
Compare current versus historical routing before attributing any difference to
the host, and compare current catalogue versus current routing for the
catalogue effect. Source hashes allow an engine and runner diff if the routing
runs diverge.

The `trace` job captures one warmed batch-80 replay per case and configuration
after the main timing runs. Use trace annotations to attribute stage latency,
host launch gaps and synchronization, and correlate with clock, utilization,
PCIe, memory and power samples. Trace annotations that inspect lane counts
can introduce extra waits. Use the rollout for sustained throughput and the
traces for attribution. Set `NINJAX_PHASE6D_CONTINUATION_PROBE=1` on this job
to collect a separate prepared-source count of lanes needing A7 continuation
at batch 80. Report that sampled capacity check separately from event overflow
replays across the complete run. Full-rollout A7 fallback counters are still
unavailable with the archived executables.

## 6D.2 · Catalogue width

The match uses the archived 500,000-game bank, seed 904200, and a verified
180,224-game trajectory reference. The first 98,304 games match every one of
the 5,742,940 decisions in the original reference. The extended set contains
10,543,914 decisions. No extra team generation is needed.

| Catalogue width | Full steady batches | Steady decisions per config | Predicted complete active lanes |
| ---: | ---: | ---: | ---: |
| 16,384 | 120 | 1,966,080 | 80.95% |
| 24,576 | 120 | 2,949,120 | 73.72% |
| 32,768 | 120 | 3,932,160 | 67.93% |
| 49,152 | 120 | 5,898,240 | 58.13% |
| 65,536 | 120 | 7,864,320 | 51.55% |
| 98,304, optional | 60 | 5,898,240 | 45.29% |

Run one width at a time with A0 and A7-1024. The steady and complete
measurements share one process and its compiled stages but start from fresh
state and keys. The complete run still uses the original 98,304 games.
Compare 120-batch jobs only with one another. If the optional width has
measured headroom, compare it with the first 60 entries of the same steady
`batch-seconds.npy` metric at other widths. Use the per-batch active counts
for the fixed-width drain, since the runner's `tail_batches` counts changes
in shape.

Inspect the completed width before increasing it. Stop on sustained
throughput plateau, build or execution memory pressure, or lost parity.
Check pod RAM and GPU memory independently and retain failed logs.

## 6D.3 · Compact routing candidates

| Case | Enabled changes |
| --- | --- |
| R0 | Existing compact `attempt_route` and shared catalogue |
| R1 | R0 plus forwarded and repeated `finalize_move` outputs |
| R2 | R0 plus forwarded and repeated `setup_action` outputs, retaining the idle and move flags |
| R1-R2 | R0 plus both adapters |

Compare all semantic fields on the captured lanes against R0 before each
candidate's packed-32 A0 and A7-1024 measurements at width 16,384. Each stage
restores the existing output layout, including typed keys and events.
`compile.json` reports logical and unique output bytes, forwarded leaves,
duplicates and compiler estimates. Verify device copies and host dispatch
effects in a representative trace if an adapter improves warmed timing or
peak memory.

The local abstract lowering used the captured catalogue schema at width
16,384. Nominal output size was 943 to 476 MiB at R0, 302 to 101 MiB
at R1, and 302 to 129 MiB at R2. These are JAXPR output sizes. GPU buffer
traffic and performance remain to be measured.

The rollback audit identified these lifetimes for subsequent R3 and R4 work.

| Snapshot | Commit condition and state to preserve |
| --- | --- |
| `before_effects` | Restore the pre-effects pair if effects are bypassed. |
| `before_accuracy` | Preserve the delayed scheduling pair when the immediate accuracy path is discarded. |
| `before_hit` | Restore the post-accuracy pair when hit setup is discarded. Preserve the separate event context. |
| `before_dispatch` | Restore the pair after move usage and call preparation if the dispatch does not commit. |
| `before_use` | Preserve the interrupted pair before PP and called-move setup. |
| `before` | Restore the original pair for a non-move branch. |

R3 and R4 are still designs. Use leaf-level dataflow across each branch
before sharing a base, starting with exact forwarded leaves and keeping
branches' selected states and keys distinct. Measure live ranges as well as
output size. Target misses, immunities, delayed moves, failed calls,
interruptions, switches, inactive lanes and successful hits when screening
snapshot changes. The three sampled captures alone do not establish coverage
for those branches.

## Launch from the prepared bundle

The pod setup follows the [Runpod test preparation guide](../runpod-test-preparation.md).
`unpack.sh` checks the transfer manifest and all three source inventories.
Use it in the verified image runtime, or set
`PHASE6D_EXTRACT_SITE_PACKAGES=1` on the compatible Python 3.14 base to
extract the archived packages. In that case add the extracted site-packages
directory to `PYTHONPATH` as printed by the script. The launcher checks JAX
and jaxlib 0.12.1 and the 4090 before running. The bundle is 4.53 GiB, or
roughly eight minutes at 10 MB/s before checksum verification. Allow at
least 35 GiB free for inputs, layer and cache extraction, and results.
The measured later catalogue
session took about 50 minutes for one pair of windows, including setup and
build. Use that as an initial planning unit per source or width, with a wide
allowance for different cache hit rates and unmeasured larger widths.

Use a detached shell or supervisor for each invocation. Keep the same
workspace and pass a fresh results directory per phase or sweep width. Use
the same routing results directory for R0 and its candidates so replay can
find the baseline. Run the width and routing cases serially and review their
reports before moving on.

```bash
incoming=/workspace/incoming
work=/workspace/phase-six-d
result=/workspace/phase-six-d-results
bash "$incoming/unpack.sh" "$incoming" "$work"
launcher="$work/prepared/tools/run_phase_six_d.sh"
bash "$launcher" "$work" "$result/parity" parity --execute
bash "$launcher" "$work" "$result/regression" regression --execute
bash "$launcher" "$work" "$result/trace" trace --execute
bash "$launcher" "$work" "$result/sweep-16384" sweep 16384 --execute
bash "$launcher" "$work" "$result/routing" routing R0 --execute
bash "$launcher" "$work" "$result/routing" routing R1 --execute
```

Each invocation records the current phase, PID, exit status, per-case logs
and host/GPU telemetry. Routing telemetry goes under `invocations/<case>/`.
The launcher prints
the runnable case and validation manifests when `--execute` is omitted.
After execution, verify the results and terminate the test session using the
handoff checklist, including separate cache export and shutdown confirmation.

## RTX 4090 run · 27 December 2026

Pod `ao2y7cfz271ybm` completed the regression, traces, five width cases,
and R0, R1, R2 and R1-R2. Sampled semantic parity passed. All complete
rollouts matched 5,742,940 decisions and recorded zero event replays.
Archives and SHA-256 verification are in `.profiling/phase-six-d-results/`.
The trace launcher returned 2 after all three traces completed because its
script was edited during execution. The individual comparison and trace files
were retained. The launcher reference and monitor lock handling were corrected.

The same-host historical A7 complete rate fell from 17,172 to 12,376 decisions/s
in the end repeat. This 27.9% drift confounds source and representation
comparisons. Current routing reached 17,366 and catalogue 16,617 in between.
These single measurements do not isolate the historical regression.

| Catalogue width | Steady A7 decisions/s | Complete A7 decisions/s | Complete active fraction |
| ---: | ---: | ---: | ---: |
| 16,384 | 18,352 | 15,341 | 80.95% |
| 24,576 | 25,145 | 20,272 | 73.72% |
| 32,768 | 30,341 | 24,209 | 67.93% |
| 49,152 | 37,980 | 26,548 | 58.13% |
| 65,536 | 42,169 | 27,143 | 51.55% |

At width 16,384, complete A7 rates for R0, R1, R2 and R1-R2 were
24,781, 25,411, 28,053 and 29,293 decisions/s respectively. Host drift
and sequential case order limit causal conclusions. A7 continuation fallback
was not counted over full rollouts. Sampled parity does not cover every rare
mechanic. The optional 98,304 width was not run.
