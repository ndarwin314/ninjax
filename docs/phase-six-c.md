# Phase 6C state compaction experiments

The experiment isolates compact stat-effect storage, fewer routing outputs,
and compact saved move records. Each schema uses a separate process. Within
each process, the Phase 6A shared runner reuses compiled stages between A0
and A7 and between steady and complete rollouts. The persistent cache is shared.

| Case | Compact stats | Routing outputs | Saved moves |
| --- | --- | --- | --- |
| control | int32 | original | int32 |
| stat | int8 | original | int32 |
| routing | int32 | deduplicated | int32 |
| saved | int32 | original | bytes |
| combined | int8 | deduplicated | bytes |

The routing candidate reconstructs outputs that are direct inputs or the same
JAXPR variable. It retains the rollback logic and route layout. Distinct
historical states are still carried.

Stat compaction is experimental. It accepts only values in the int8 range.
The benchmark validates its team bank before rebuilding the move trees,
including doubled Growth stages. The normal configuration retains int32.
The saved codec preserves float bit patterns and decodes with the move schema.
Both storage options must be selected before importing Ninjax.

## Cross-representation parity screen

Run the parity screen before performance measurements. It first uses the
legacy layout and A0 to advance the 98,304-game bank at width 16,384. At
batches 0, 80 and 250, it saves 128 evenly spaced lanes, their actions,
coordinates and active flags. The capture also compares the A7 result to A0
within the legacy layout. These selected lanes are a sample of each full
batch, including inactive lanes if they happen to be selected.

The replay process converts the same captured inputs into each representation,
checking saved and live stat ranges before narrowing. It compiles one shared
A7 runner per representation, then compares all selected lanes' semantic
input state and actions, output state, observation, timestep, acceptance and
PRNG key words and algorithm. The three saved-move
record types are decoded first. Values and shapes must match, and only the
eight stat fields may differ in integer width. Differences produce a failing
exit status and a per-batch JSON report. The control and each of the stat,
routing, saved and combined cases run once, with a shared persistent cache.
Snapshot files are trusted local artifacts because they use pickle.

```bash
tools/run_phase_six_c_parity.sh /workspace/results/phase-six-c-parity --execute
```

Override `NINJAX_CAPTURE_WIDTH` and `NINJAX_PARITY_LANES` as needed. A
128-lane replay with a 1,024-slot continuation capacity cannot exercise
continuation overflow. Coverage for overflow comes from focused tests and
would require a wider replay for a GPU check. A passing sampled screen is not
proof for unselected lanes or unseen battles. The GPU screen passed for all five layouts. See the
[measured results](gpu-handoff.md#phase-6c-and-catalogue-comparison).
The later shared catalogue comparison used a separate two-layout run.

## Performance batch

Run on the approved pod after uploading the source, bank and reference. Set
`NINJAX_WIDTH`, `NINJAX_TEAM_BANK`, `NINJAX_REFERENCE`, and
`NINJAX_CACHE_DIR` to override defaults. Add `--execute` to run the jobs.

```bash
tools/run_phase_six_c.sh /workspace/results/phase-six-c --execute
```

Each case includes A0 and A7-1024, a 160-batch full-width window and a complete
98,304-game continuous rollout. Results include compiler memory estimates,
cache events, setup, timings and trajectory checks. The initial public-step
comparison is within each representation. Trajectory counts alone cannot prove
cross-representation state parity. Run the parity screen and verify its results
before relying on throughput results. Start at width 16,384 and profile outside
the throughput window after validating parity and memory usage.
