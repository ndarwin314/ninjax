# Graph parameter updates in attempt/routing and damage

The largest identified source in **attempt/routing** is the copy-out of the
compiled stage’s return tuple. In the **damage** stage it is the per-hit loop
body, especially the kernels that append events and update battle state.

This run replayed both mixed queued passes at actual width eight on the Radeon
RX 6650 XT with command buffers enabled. It captured HIP graph node
construction and parameter updates, graph executable identities, device copy
sizes, and registered kernel symbols. Each warm number below is the median
over six stage calls, three per queued pass. The callback intervals measure
host API wall time in this instrumented run. The earlier native
trace's kernel-gap durations use a different timing window.
[Earlier graph-update timing](staged-wall-time-by-activity.md#graph-parameter-updates-by-staged-function)

## Attempt and routing

| Memcpy-node update source | Updates per call | Median update time |
| --- | ---: | ---: |
| Inputs copied directly into the return tuple | 1,911 | 43.4 ms |
| Computed values copied into the return tuple | 565 | 13.1 ms |
| Temporary copies | 375–376 | 3.9 ms |
| **All memcpy-node updates** | **2,851–2,852** | **60.5 ms** |

The 2,476 return copies together took 56.5 ms at the median. Their graph
nodes align with an uninterrupted copy block at the end of the scheduled
entry computation. Of the 1,911 direct copies, 666 carry the incoming
queued-action context, 1,140 populate the six move and hit rollback snapshots,
and 105 populate the live battle result. The direct copies in the queued
context took 14.9 ms. The direct copies in rollback snapshots took 26.1 ms.
[Stage return structure](../../tools/benchmark_staged_step.py#L194)

Attempt/routing also issued 904 kernel-node updates per call, taking 13.6 ms
at the median. The largest kernel-source groups were tree-indexing gathers
(113 updates, 2.5 ms), event appends (194 updates, 2.4 ms), and temporary
move-slot writes (58 updates, 0.6 ms).
[Tree-indexing gather](../../ninjax/tree.py#L20) ·
[Temporary slot write](../../ninjax/moves/execution.py#L473)

## Damage and hit reactions

The scheduled body of the multi-hit loop (`while.1429`) contained 2,473
kernel-node updates and 1,017 memcpy-node updates per call. Together they
took **52.6 ms** at the median, about **83%** of the damage stage’s total
parameter-update time. The entire stage issued 3,650 kernel-node updates
(47.7 ms) and 1,745 memcpy-node updates (15.9 ms) per call.
[Multi-hit loop](../../ninjax/moves/multi_hit.py#L209)

| Source frame of the aligned damage kernel | Updates per call | Median update time |
| --- | ---: | ---: |
| `_append_event` | 816 | 12.1 ms |
| `record_faint` | 191 | 2.9 ms |
| `update_active_fields` | 199 | 2.6 ms |
| `_schedule_cud_chew` | 188 | 2.5 ms |
| `_consume_held_item` | 193 | 2.3 ms |
| `_append_boost_changes` | 128 | 1.6 ms |
| `remember_item` | 124 | 1.5 ms |

The ordered alignment also identified 118 damage copy updates per call with
the 45,056-byte event-data shape, `s32[8,128,11]` (1.3 ms), and 235 with the
4,096-byte per-event array shapes (2.4 ms). The latter includes multiple
event fields with the same size.
[Event buffer layout and append](../../ninjax/records/events.py#L83) ·
[Faint recording](../../ninjax/side/faint_effects.py#L176) ·
[Item state updates](../../ninjax/side/item_effects.py#L338)

## Attribution and verification

The analysis matched all warm kernel-update symbols to optimized HLO. To
distinguish sites that share a compiled symbol, it also aligned the ordered
graph construction records to the scheduled HLO within each executable.
Each accepted match used a unique complete sequence of kernel families and
copy byte sizes. All attempt/routing nodes aligned. In damage, 3,551 of
3,650 kernel updates and 1,694 of 1,745 copy updates uniquely aligned per
call. Three small damage graphs matched multiple HLO regions, so their
updates are excluded from the source rows. Fused kernels use their
matched HLO instruction’s leaf source frame. The counts describe compiled
graph updates and can include speculative work from batched control flow.

Both route and damage matched all 3,077 saved stage outputs on each pass.
Peak process RSS was 3,649 MiB and the persistent compilation cache was
disabled. The run reused the existing width-eight archives.
[Replay and parity log](../../.profiling/graph-update-detail/replay-progress.json) ·
[Ordered node attribution and per-call data](../../.profiling/graph-update-detail/ordered-node-attribution.json) ·
[Local ROCm callback tool](../../.profiling/graph-update-detail/graph_trace.cc) ·
[Replay launcher](../../.profiling/graph-update-detail/run.sh) ·
[Attribution script](../../.profiling/graph-update-detail/specifics.py)
