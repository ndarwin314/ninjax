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
[measured results](gpu-baselines.md#phase-6c-and-catalogue-comparison).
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

## Remaining routing work

The [stage selector](../../tools/benchmark_optimized_step.py) applies the
[output adapter](../../tools/staged/staged_route_commit.py) only to fused
`attempt_route`. It reuses input buffers and identical JAXPR variables,
then rebuilds the original tuple. It cannot infer that two independently
computed values are equal or remove a snapshot needed only on failure.
Damage, status and hit finalization already have specialized adapters.
Measure incremental savings against those adapters.

The [Phase 6D package](phase-six-d.md#6d3--compact-routing-candidates) includes
R0 through R2. The remaining experiments follow in order at 16,384 catalogue lanes.
Sizes are compiler estimates for inputs and outputs, not measured copies.

| Test | Boundary | MiB in / out | Change to evaluate |
| --- | --- | ---: | --- |
| R0 | Current compact routing | 101 / 476 at attempt_route | Count forwarded, repeated and distinct leaves by path on the current schema. |
| R1 | finalize_move | 599 / 302 | Bypass forwarded metadata and repeated outputs. Preserve the setup tree used by the move bypass. |
| R2 | setup_action | 101 / 302 | Keep original queue state outside the returned tuple where identical. Check the existing idle adapter and preserve prepared state where it differs. |
| R3 | attempt_route → finalize_hit | 396 / 99 at finalize_hit | Audit before_effects, before_accuracy and before_hit. Store only changed leaves against a shared base where proven safe. |
| R4 | attempt_route → finalize_move | 599 / 302 at finalize_move | Narrow before, before_use and before_dispatch separately. Restore the correct state and key at each conditional commit. |
| R5 | A7 continuation | Recompute for catalogue | Check whether invariant fields can bypass scatter. Exclude gather inputs only after proving callbacks never read them. |

Start with the [stage definitions](../../tools/benchmark_staged_step.py).
The local `.profiling/state-audit/` tables predate the catalogue. Recompute
leaf sizes and eliminate candidates with no removable bytes before GPU runs.
Do not donate retained inputs. Preserve branch and PyTree compatibility,
queue ordering, event context, PP, called-move restoration and PRNG keys.
Test misses, immunity, failed calls, switches, inactive lanes and successful
hits. Compare semantic outputs, then run matched A0 and A7 complete windows
for individual candidates and their combination. Record device copies,
peak memory, latency and accepted decisions/s. Keep sparse queue selection
(6B) separate so lane-count changes do not confound the result.
