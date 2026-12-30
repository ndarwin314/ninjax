# Phase 6F · Runpod experiment plan

Completed on an RTX 4090. See the [results and recommendations](phase-six-f-results.md). The [6E graph audit](phase-six-e-graph-audit.md)
motivates these comparisons. Routine defaults stay at width 65,536, catalogue,
A7-1024 and packed 32. This screen uses width 32,768 throughout so F1
(two workers) and F4 (three workers) share the same compiled stages.

## Matrix

Each row runs both layouts with the same seed 904200, catalogue, compact routing
and refill chunk 256. Compare within layout. Every complete run checks all
98,304 game IDs and 5,742,940 decisions against the original reference.
Separate 40-batch steady windows use the existing extended bank of 180,224 games.
Short GPU captures and lane diagnostics are excluded from performance results.

| Group | Variant | Change relative to control |
| --- | --- | --- |
| main | control | Packed 32 and A7-1024 |
| 6F.1 | pending_event | Append the Substitute condition after conditional HP payment, preserving payment order |
| 6F.2 | narrow_hits | Remove four invariant fields from the compact continuation loop carry, retaining capacity 1,024 and full-width fallback |
| 6F.3 | narrow_stat | Keep player, source, ability and opposing flag outside the ordered stat scan carry |
| 6F.3 | compact_lanes | Gather up to 8,192 eligible status lanes, scatter in order and fall back to full width above capacity |
| 6F.4 | defer_refill | Rely on device dependencies after replacement and drain outstanding work before stopping the timer |
| main | repeat | Restore original control stages |
| 6F.1 | events24 | Packed 24 with overflow replay from the original input and keys, preserving full 128-slot sidecars |
| 6F.4 | restart | Repeat packed 32 controls in a fresh interpreter on the same host with cache-miss logging |

Use the combined plan. The main process retains compiled control objects and
builds only changed routes and separate probes once. Event capacity is fixed
at import, so packed 24 has its own process. The restart measures persistent
cache reuse and brackets packed 24. All processes share the verified 6E cache
directory. Distinct shapes and changed compiler inputs can still miss.
Standalone phases include matched controls. 6F.1 also includes the restart.

## Prepare and launch

From the project root with the project virtual environment active, run
`bash tools/prepare_phase_six_f.sh`. Transfer the **contents** of
`.profiling/phase-six-f-prep/transfer/` with symlinks dereferenced.
Follow [Runpod preparation](../runpod-test-preparation.md) for access checks,
disk sizing, transfers and shutdown. Use a fresh workspace on one RTX 4090
with an AMD64 Python 3.14 interpreter and the compatible NVIDIA driver.
For the archived runtime use the following commands. Inside the verified
image omit the extraction flag and runtime PYTHONPATH addition.

```bash
incoming=/workspace/incoming
work=/workspace/phase-six-f
results=/workspace/phase-six-f-results
PHASE6F_EXTRACT_SITE_PACKAGES=1 bash "$incoming/unpack.sh" "$incoming" "$work"
export PYTHONPATH="$work/runtime/usr/local/lib/python3.14/site-packages${PYTHONPATH:+:$PYTHONPATH}"
launcher="$work/prepared/tools/run_phase_six_f.sh"
bash "$launcher" "$work" "$results" all
nohup bash "$launcher" "$work" "$results" all --execute > /workspace/phase-six-f.log 2>&1 </dev/null &
```

Replace `all` with `6F.1`, `6F.2`, `6F.3` or `6F.4` for individual
plans. Preview omits execution and requires no GPU. Monitor
`monitor/runner.log` and each group's `checkpoints.jsonl` periodically.
Retain logs including restart cache misses. Stop on parity failures.

## Acceptance and analysis

- Require exit status 0, 36 validated timing windows, nine separate trace
  summaries and no unexplained profiling gaps in the combined plan. Review
  `data/complete.json`, `validated.json` and per-group `session.json`.
  Separate setup, control builds, variant lowering, compile/cache loading,
  warmup, warmed throughput and total elapsed time.
- Each shard compares its first full step against scalar CPU execution.
  Each trajectory checks action, transformation, event count and length.
  The separate F1 diagnostic pass compares all output leaves of each
  changed stage on the first live route per shard. These checks do not
  compare every event payload on every decision. Retain all replay sidecars.
  Report replay count and elapsed time alongside packed-24 throughput.
- Inspect `main/F1-diagnostics/complete/<shard>/{damage,status}.jsonl`.
  Each line represents a route invocation including warmup. Counts include
  physical padded lanes if eligible. Use logical hit counts and overflow
  flags at 512 and 1,024 to decide whether to test a smaller A7 bucket.
  Inspect status handler counts, nonzero move boost entries and frequency
  above 8,192 before tuning the initial status bucket. Hardware occupancy
  needs separate measurement.
- Use the [6E telemetry definitions](phase-six-e.md#evidence-and-acceptance).
  Host markers use monotonic seconds. Readback includes queued GPU work.
  Compare refill submission and wait intervals with the next readback.
  F4 complete starts every game immediately, providing a no-refill control.
  Inspect F1 complete and both steady windows for actual replacements.
  CUDA graph coverage uses summed device event durations, with host
  correlation IDs supplementing direct graph IDs. Missing IDs give unknown
  coverage. Trace intervals cover batches 30 and 31 only.
- Compare candidates to both surrounding controls. Confirm promising
  gains of at least 5% with paired repeats before adoption. Verify results
  and cache archives separately by SHA-256 and contents after download,
  then stop the pod and confirm its final state.
