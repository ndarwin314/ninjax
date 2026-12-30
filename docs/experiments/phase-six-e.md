# Phase 6E · GPU utilization, refill and concurrent batches

Completed on one RTX 4090. See the [local graph audit](phase-six-e-graph-audit.md)
for results, measurement limits and Phase 6F candidates.

## Matrix

Use packed 32-slot events with recovery, the shared catalogue, R0 routing,
A7-1024 and seed 904200 throughout. Each measured case runs 40 fully occupied
calls per worker, then starts fresh and drains all 98,304 reference games.
The steady window uses the verified 180,224-game extension. Simulation showed
both 65,536-lane workers can sustain 42 full calls, the limiting case.
Compare 40-call windows only to other 40-call windows.

| Phase | Case | Workers × width | Replacement chunk | Purpose |
| --- | --- | ---: | ---: | --- |
| 6E.1 | E0 / F0 | 1 × 65,536 | 256 | Baseline and trace |
| 6E.2 | E1 | 1 × 65,536 | 512 | Synchronous refill |
| 6E.2 | E2 | 1 × 65,536 | 1,024 | Synchronous refill |
| 6E.2 | E3 | 1 × 65,536 | 2,048 | Synchronous refill |
| 6E.2 | E4 | 1 × 65,536 | 1,024 | Compare with E2 using a four-chunk host queue |
| 6E.3 | F1 | 2 × 32,768 | 256 | Match E0 total capacity |
| 6E.3 | F2 | 2 × 49,152 | 256 | Match F4 and F5 total capacity |
| 6E.3 | F3 | 2 × 65,536 | 256 | Same executable as E0, maximum concurrency by lane count |
| 6E.3 | F4 | 3 × 32,768 | 256 | Three independent submissions |
| 6E.3 | F5 | 1 × 98,304 | 256 | Single wide executable |

Run `all` to share E0 across phases. The default width runs E0, E1–E4,
F3 and E0-repeat. Then run F1/F4, F2 and F5 in separate width groups.
One process per static width shares its stage executables and warmed A7
variant. Chunk changes can still compile new reset and scatter shapes.
The next process releases the previous width's device allocations and
reuses the same persistent cache. A standalone 6E.2 or 6E.3 includes
its own baseline and repeat.

Each worker uses a disjoint contiguous range of global game IDs with
independent battle state, policy inputs and counters. Workers synchronize
after warmup and scalar parity, then again before trace compression. Compute
throughput over the earliest start to the latest finish. Worker durations
overlap. The E4 producer starts inside timing, initializes states on the
device, stores them on the host and joins before timing ends. Count producer
work and any unused inventory. Check high-water depth and consumer wait.

Use saved game IDs to assess differences in steady game mix. Complete runs
cover exactly the same games, but F3 starts with padding because it has
131,072 slots. A fully assigned initial suite has no subsequent replacements.
Cross-width comparisons are exploratory given sequential execution and the
host drift observed in 6D. Confirm a winner with a matched repeat. Host
threads permit overlapping submissions. Verify actual device concurrency in
the timeline before attributing any gains to kernel overlap.

## Runpod handoff

Follow [Runpod preparation](../runpod-test-preparation.md) for provisioning,
host-key checks, monitoring, transfers and shutdown. Rebuild after source
edits with `bash tools/prepare_phase_six_e.sh`. Transfer the **contents** of
`.profiling/phase-six-e-prep/transfer/` with symlink dereferencing. It includes
the runtime image, current source, both references, team bank and the
verified 6D cache. Allow at least 30 GiB of available disk for extraction,
traces and separate exports. At 10 MB/s the 4.3 GiB upload takes about
8 minutes. Budget roughly 2–4 hours for execution based on 6D timings,
subject to cache hits, contention and the new widths. Allow additional
verification and download time based on measured output size and bandwidth.

On a clean Linux AMD64 Python 3.14 host with the compatible NVIDIA driver,
use the archived dependencies below. Omit the extraction flag and PYTHONPATH
change if running inside the verified runtime image.

```bash
incoming=/workspace/incoming
work=/workspace/phase-six-e
results=/workspace/phase-six-e-results
PHASE6E_EXTRACT_SITE_PACKAGES=1 bash "$incoming/unpack.sh" "$incoming" "$work"
export PYTHONPATH="$work/runtime/usr/local/lib/python3.14/site-packages${PYTHONPATH:+:$PYTHONPATH}"
launcher="$work/prepared/tools/run_phase_six_e.sh"
bash "$launcher" "$work" "$results" all
nohup bash "$launcher" "$work" "$results" all --execute > /workspace/phase-six-e.log 2>&1 </dev/null &
```

Use a fresh results directory. For a standalone run replace `all` with
`6E.1`, `6E.2` or `6E.3`. Inspect `monitor/runner.log` and the latest
`data/<width>/checkpoints.jsonl` periodically. Check failures and OOMs
immediately. Preserve partial evidence. Do not mutate running sources.

## Evidence and acceptance

- Check `monitor/exit-status`, `data/complete.json` and
  `data/validated.json`. The combined plan has 22 measured windows and
  10 diagnostic captures. Every complete run must match 5,742,940 ordered
  decisions, all game lengths and the initial scalar step for each worker.
  Check event replays separately. A7 continuation fallback is not counted.
- Each width records source hashes, setup and wall time, stage lowering and
  backend compile/load times, cache events and warmup. Check `compile.json`,
  `session.json` and `checkpoints.jsonl` for stage argument, output, alias
  and temporary byte estimates, logical output shapes and sizes, host RSS,
  PSS and JAX allocator statistics. Logical bytes may alias. Compiler
  estimates do not measure actual transfers or peak live device memory.
- `samples.jsonl` and launcher telemetry record host and GPU memory,
  process CPU, available memory, cgroup limits, power, clocks, utilization
  and PCIe activity. Window summaries exclude compilation and profiling
  from sampled execution averages. Use checkpoint timestamps to distinguish
  live execution RSS from process high-water marks.
- Each shard stores `batches.csv`, latency samples, replay and refill
  counters, selection dispatch and readback waits, queue statistics where
  applicable and compressed per-decision evidence. Readback wait includes
  outstanding device work.
- Each distinct schedule gets a separate replay after timing at its width.
  Capture zero-based batches 30 and 31. Inspect `traces/<case>/trace-summary.json`
  and raw traces for kernel counts and durations by name and HLO module,
  host stage annotations, H2D, D2H and D2D transfer counts, bytes and
  durations. GPU idle is the uncovered time between first and last recorded
  device events after merging overlapping intervals. Exclude trace edges.
  Samples and short captures do not measure whole-run transfer totals.
  Review `profiling_gaps` and per-trace limitations. Missing events or sizes
  are unknown. Never infer a zero transfer volume from missing telemetry.
- After the final writer exits, archive results and `cache/jax` separately,
  compute SHA-256 on the pod, download and verify both archives locally,
  inspect contents and confirm pod shutdown per the handoff checklist.
