# Width-eight wall time by activity

## CUDA test configuration

Use the compact-dispatch schedule with actual `vmap` width eight and default
XLA flags for CUDA testing. Leave `XLA_FLAGS` unset and use `--buffers on`
with the compact replay runner so it selects the matching CUDA archive. Use
`JAX_PLATFORMS=cuda,cpu` and disable the persistent JAX compilation cache for
benchmark runs.

## CUDA mixed workload

The RTX PRO 4000 Blackwell ran all eight lanes with JAX 0.12.1 at commit
`c784739`. The compact schedule matched the saved control across all 401
output leaves. Across 21 warmed, synchronized batches, uninstrumented
median latency was 148.2 ms. The 21 interleaved batches with stage timers
had a 147.6 ms median and a 153.6 ms mean.

The table partitions mean host wall time per batch. Stage ranges sum
repeated calls and include submission and blocking inside the call. The
usual end-of-batch synchronization has its own row. GPU execution can
overlap the host ranges.

| Activity | Mean wall time (ms) | Share |
| --- | ---: | ---: |
| Validate decision | 1.26 | 0.8% |
| Prepare turn or replacement | 5.91 | 3.8% |
| Set up queued actions | 7.79 | 5.1% |
| Move and continuation checks | 2.99 | 1.9% |
| Move attempt and hit routing | 23.61 | 15.4% |
| Damage and hit reactions | 42.56 | 27.7% |
| Status routing | 3.97 | 2.6% |
| Hit finalization | 8.87 | 5.8% |
| Move finalization | 16.94 | 11.0% |
| Switch, recharge, and checkpoint dispatch | 10.85 | 7.1% |
| Retire queued actions | 10.31 | 6.7% |
| Finish turn and resolve field effects | 6.80 | 4.4% |
| Build observations and time step | 1.52 | 1.0% |
| Final result wait | 4.49 | 2.9% |
| Outside marked activities | 5.73 | 3.7% |
| **Total** | **153.60** | **100%** |

A separate CUPTI trace of three warmed batches averaged 244.9 ms per
window. The union of recorded GPU activity covered 55.0 ms (22.5%), with
189.8 ms outside recorded device intervals. Each window recorded 58,221
kernels, including 58,173 with a CUDA graph node ID. Use the unprofiled
sample for end-to-end latency because tracing lengthened the windows.

The host samples, GPU activity summary, and Perfetto trace are under
`/workspace/ninjax-cuda-c784739/` on the benchmark Pod. Their filenames are
`cuda-mixed-wall-time.json`, `cuda-mixed-gpu-activity.json`, and
`cuda-mixed-perfetto-trace.json.gz`.

## Local ROCm results

Compact dispatch ran the mixed workload in **366.4 ms per batch** with command
buffers off and **824.3 ms** with them on. Damage was the largest marked
activity in both mixed profiles. The largest activity changed to end-of-turn
processing or dispatch on the no-move fixture, and to status processing or
attempt and routing on the condition-heavy fixture.

These results use the saved compact-dispatch schedule on the Radeon RX 6650 XT
at actual `vmap` width eight. The paired control is the saved combined staged
schedule. Each end-to-end latency uses seven alternating, unprofiled,
synchronized samples, with one batch in flight. Each trace breakdown uses a
single separate warmed ROCprofiler invocation per workload and configuration.
[Optimization replay and fixtures](staged-compact-dispatch-events-results.md)

## End-to-end latency and throughput

| Command buffers | Workload | Accepted lanes | p50 control → compact (ms) | Compact range (ms) | Accepted decisions/s control → compact |
| --- | --- | ---: | ---: | ---: | ---: |
| Off | Mixed | 8 | 374.4 → 366.4 | 331.4–390.3 | 21.36 → 22.05 |
| Off | No moves | 8 | 228.4 → 215.7 | 195.2–222.8 | 35.42 → 37.58 |
| Off | Scheduler | 4 | 584.4 → 523.7 | 502.5–579.2 | 6.93 → 7.47 |
| Off | Condition-heavy | 8 | 337.2 → 328.9 | 328.2–335.4 | 23.69 → 24.21 |
| On | Mixed | 8 | 857.4 → 824.3 | 776.0–873.6 | 9.31 → 9.68 |
| On | No moves | 8 | 375.1 → 359.7 | 350.4–430.8 | 21.21 → 20.81 |
| On | Scheduler | 4 | 1,066.5 → 1,011.0 | 961.3–1,142.1 | 3.74 → 3.85 |
| On | Condition-heavy | 8 | 692.0 → 654.4 | 611.4–725.6 | 11.51 → 12.18 |

Throughput divides total accepted decisions by total sample wall time.
With command buffers on, the compact no-move median improved by 15.4 ms.
Longer samples pulled aggregate throughput down by 0.40 decisions/s.
[Buffers-off samples](../../.profiling/compact-events/off-8/replay-dispatch.json)
· [Buffers-on samples](../../.profiling/compact-events/on-8/replay-dispatch.json)

## Mixed workload activity breakdown

Host wall time is elapsed time inside the caller’s stage marker, summed over
both queued passes where applicable. It includes submission and blocking inside
the call. GPU time is the union of recorded kernel intervals associated with
that activity’s HIP submissions. Asynchronous GPU work can extend past a host
marker, so host and GPU columns describe overlapping views.

| Activity | Off host wall (ms) | Off GPU kernels (ms) | On host wall (ms) | On GPU kernels (ms) |
| --- | ---: | ---: | ---: | ---: |
| Validate decision | 3.6 | 0.5 | 3.5 | 0.4 |
| Prepare turn or replacement | 93.1 | 14.4 | 30.2 | 10.6 |
| Set up queued actions | 25.1 | 4.9 | 65.4 | 8.6 |
| Move and queue continuation checks | 32.8 | <0.1 | 36.5 | <0.1 |
| Move attempt and hit routing | 79.6 | 13.2 | 239.9 | 15.0 |
| Damage and hit reactions | 209.4 | 29.3 | 370.4 | 63.9 |
| Status routing | 21.0 | 1.3 | 14.8 | 0.8 |
| Hit finalization | 35.9 | 2.5 | 30.8 | 2.0 |
| Move finalization | 72.7 | 7.2 | 72.1 | 12.7 |
| Switch, recharge and checkpoint dispatch | 73.8 | 9.5 | 48.5 | 10.4 |
| Retire queued actions | 36.5 | 5.6 | 49.2 | 6.2 |
| Finish turn and resolve field effects | 144.9 | 24.6 | 73.7 | 35.5 |
| Build observations and time step | 8.9 | 0.8 | 13.5 | 0.8 |
| Outside marked activities | 21.4 | 0.0 | 217.9 | 0.0 |
| **Profile window** | **858.7** | **113.7** | **1,266.4** | **166.7** |

The unmarked host time includes activity between stage calls and the final
result wait. This trace has no separate final-wait marker. A zero in the
unmarked GPU column means the recorded kernels were attributed to a
submission activity, even if they executed during unmarked host time.

With buffers off, the leading marked scopes were damage (209.4 ms), finish
(144.9 ms), and preparation (93.1 ms). With buffers on, damage (370.4 ms) and
attempt/routing (239.9 ms) were the two largest scopes. The no-move trace was
led by finish and dispatch at 123.3 and 118.9 ms with buffers off, and by
dispatch at 220.0 ms with them on. The condition-heavy trace was led by status
routing at 204.0 ms off and attempt/routing at 222.1 ms on. The scheduler
fixture has end-to-end timing samples in this run.
[Buffers-off activity data](../../.profiling/compact-events/off-8/wall-time-by-activity.json)
· [Buffers-on activity data](../../.profiling/compact-events/on-8/wall-time-by-activity.json)

## Device and host activity

| Mixed compact trace | Buffers off | Buffers on |
| --- | ---: | ---: |
| Recorded GPU kernels other than named copies | 72.3 ms (8.4%) | 112.6 ms (8.9%) |
| GPU kernels explicitly named as copies | 41.5 ms (4.8%) | 54.1 ms (4.3%) |
| Window time without a recorded GPU kernel | 744.9 ms (86.8%) | 1,099.7 ms (86.8%) |
| Wall time covered by any recorded HIP API | 369.2 ms | 760.6 ms |
| HIP synchronization call coverage | 53.7 ms | 188.5 ms |
| HIP kernel-launch call coverage | 213.5 ms | 3.1 ms |
| HIP graph-launch call coverage | 0.0 ms | 119.0 ms |
| HIP copy call coverage | 101.4 ms | 0.5 ms |

HIP coverage measures the union of intervals within each category. HIP
categories can overlap, and recorded synchronization can include waiting for
queued work. The capture has kernel and HIP API intervals. Separate device
transfer intervals are unavailable. The time without a recorded kernel
therefore has limited attribution.

### Breakdown of time without a recorded GPU kernel

The rows below partition the mixed compact-dispatch trace at each timestamp.
Each row excludes intervals covered by any recorded GPU kernel. The HIP
rows use host API call spans. The rows outside HIP use the surrounding
ROCTx markers, with the interval after the observation call shown separately.

| Activity during kernel gaps | Buffers off (ms) | Buffers on (ms) |
| --- | ---: | ---: |
| Inside stage calls, outside recorded HIP APIs | 379.8 | 212.3 |
| Direct HIP kernel launches | 183.4 | 2.3 |
| HIP graph launches | 0.0 | 96.8 |
| HIP graph memcpy-node parameter updates | 0.0 | 218.1 |
| HIP graph kernel-node parameter updates | 0.0 | 193.7 |
| HIP synchronization calls | 47.0 | 137.9 |
| HIP device-to-device copy calls | 82.3 | <0.1 |
| HIP device-to-host copy calls | 0.3 | 0.4 |
| Other recorded HIP calls | 0.6 | 0.5 |
| Scheduler checks, outside recorded HIP APIs | 30.2 | 31.3 |
| Before or between markers, outside recorded HIP APIs | 11.2 | 12.6 |
| After observation, outside recorded HIP APIs | 10.2 | 193.7 |
| **Total without a recorded GPU kernel** | **744.9** | **1,099.7** |

Recorded HIP calls account for 313.6 ms (42.1% of kernel gaps) with buffers
off and 649.7 ms (59.1%) with them on. Graph parameter updates account
for 411.7 ms of the enabled trace’s kernel gaps. The largest marked gaps
by stage are damage (178.3 ms), finish (121.2 ms) and preparation (78.8 ms)
with buffers off, and damage (304.8 ms), attempt/routing (229.2 ms) and move
finalization (60.1 ms) with them on. Stage and HIP groupings are two views
of the same intervals.

The profile window ended 13.2 ms after the last recorded kernel with
buffers off and 145.0 ms after it with them on. The trace lacks a separate
JAX result-wait marker, device transfer intervals, and CPU stack samples.
Those gaps cannot be apportioned further among CPU execution, thread
waiting, device transfers, and instrumentation.
[Buffers-off kernel-gap data](../../.profiling/compact-events/off-8/kernel-gap-breakdown.json)
· [Buffers-on kernel-gap data](../../.profiling/compact-events/on-8/kernel-gap-breakdown.json)
· [Local interval analysis](../../.profiling/compact-events/summarize-kernel-gaps.py)

### Graph parameter updates by staged function

In the buffers-on mixed compact trace, all 32,870 graph parameter update
calls started inside a staged function marker. The times below include
only intervals without a recorded GPU kernel. Call counts include the
entire trace window. Repeated stages are summed across both queued passes.

| Staged function | Memcpy-node update (ms) | Kernel-node update (ms) | Total (ms) | Memcpy / kernel update calls |
| --- | ---: | ---: | ---: | ---: |
| Move attempt and hit routing | 134.1 | 42.4 | 176.5 | 5,704 / 1,808 |
| Damage and hit reactions | 32.6 | 96.1 | 128.7 | 3,490 / 7,300 |
| Queued-action setup | 20.4 | 8.2 | 28.6 | 1,749 / 618 |
| Move finalization | 16.7 | 11.4 | 28.1 | 1,924 / 1,352 |
| Action retirement | 4.1 | 19.3 | 23.4 | 588 / 1,858 |
| Field finish | 3.3 | 10.0 | 13.3 | 1,252 / 2,103 |
| Hit finalization | 2.6 | 3.3 | 5.9 | 648 / 520 |
| Compact dispatch | 1.0 | 1.8 | 2.8 | 430 / 468 |
| Observation | 1.5 | 1.0 | 2.5 | 305 / 185 |
| Status route | 1.8 | 0.1 | 1.9 | 560 / 8 |
| Decision validation and preparation | 0.0 | 0.0 | 0.0 | 0 / 0 |
| **Total** | **218.1** | **193.7** | **411.7** | **16,650 / 16,220** |

Attempt/routing and damage accounted for 74% of update time during kernel
gaps. Attempt/routing spent 85.8 and 90.7 ms across the two passes.
Damage spent 63.9 and 64.8 ms. Attempt/routing fuses move attempt, selection,
and hit routing. The damage stage contains the per-hit loop and reactions.
[Fused attempt and route](../../tools/benchmark_move_pipeline.py#L53)
· [Compact damage route](../../tools/staged/staged_route_experiments.py#L53)
· [Per-call trace data](../../.profiling/compact-events/on-8/kernel-gap-breakdown.json)

The HIP CSV records API names, correlation IDs, thread IDs and timestamps.
Individual update records lack graph and node handles. Attribution to a
helper inside a fused stage would require a trace that follows graph node
identities from construction to parameter update and maps each node to
its XLA command, kernel symbol, or copy buffer assignment.
The [focused graph-node replay](graph-update-source-trace.md) follows those
identities for the attempt/routing and damage stages.

## Launches, copies, and readbacks

The mixed step used 20 staged executable calls in both command-buffer modes.
The no-move step used 10, and the condition-heavy step used 20. Kernel,
named-copy and read counts were identical across command-buffer modes.

| Workload | Compact kernels | Compact named copies | Device-to-host reads | Graph launches off / on |
| --- | ---: | ---: | ---: | ---: |
| Mixed | 57,623 | 24,446 | 29 | 0 / 512 |
| No moves | 33,121 | 11,520 | 13 | 0 / 403 |
| Condition-heavy | 48,654 | 21,978 | 19 | 0 / 502 |

On mixed, compact dispatch removed 1,329 launches and 1,321 named copies
from the control, all within dispatch. Dispatch itself went from 5,813 to
4,484 kernels and from 2,989 to 1,668 named copies. Damage accounted for
12 of the full step’s 29 device-to-host reads, dispatch for six, the move
and continuation checks for three, and preparation, status, hit finalization
and finish for two each. Grouped events, a separate experiment, removed
1,088 mixed-step kernels and reduced the enabled graph-launch count from
512 to 286. Its scheduler paired median increased by 23.1–25.1 ms.
[Buffers-off native counts](../../.profiling/compact-events/off-8/counts-suite.json)
· [Buffers-on native counts](../../.profiling/compact-events/on-8/counts-suite.json)

## Cold compilation and memory

| Selected stage in the compact-dispatch schedule | Trace and lower off / on (s) | Backend compile off / on (s) |
| --- | ---: | ---: |
| Attempt and routing fusion | 23.0 / 21.7 | 41.8 / 38.4 |
| Gated damage | 66.2 / 65.6 | 106.2 / 111.6 |
| Compact dispatch | 20.3 / 18.5 | 41.8 / 34.8 |
| Field and delayed-hit finish | 29.4 / 30.6 | 101.4 / 106.2 |

The compact-dispatch build and parity check peaked at 3,256 MiB off
and 3,319 MiB on. Peak process RSS through the compact replay comparison
was 6,001 MiB off and 6,126 MiB on. The full three-candidate replay suite
peaked at 6,370 MiB off and 6,554 MiB on. Persistent compilation caching
was disabled. The inherited stage timings come from the cold builds of
their saved executables.
[Attempt/routing builds](staged-move-pipeline-results.md)
· [Gate builds](staged-gate-matrix-results.md)
· [Compact build and parity](staged-compact-dispatch-events-results.md#build-and-stage-validation)

All 78 full-step comparisons across three candidates, two modes and 13
fixtures matched all 401 public output leaves. The phase summaries were
recomputed from archived markers and kernel/HIP traces. Counts reconciled
for all 36 profiled invocation windows.
[Local trace summary command](../../.profiling/compact-events/summarize-wall-time.py)
