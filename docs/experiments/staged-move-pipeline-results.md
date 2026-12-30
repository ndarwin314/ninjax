# Move-pipeline benchmark results

The two candidates replace different parts of the staged GPU schedule. The
attempt merge runs `attempt → select_move → route_hit` in one executable.
The move gate checks the action branch after setup and bypasses the move
stages when every lane selects another action. Each candidate runs against
the same control independently.
[Optimization targets](staged-step-optimization-targets.md)

## Summary

- The merge eliminated 2,560–2,564 named copy kernels across the two mixed
  passes at each tested width with command buffers off. The median paired
  mixed-batch saving ranged from 0.1 to 41.6 ms across all six configurations.
- The gate reduced the no-move median by 39–81% and won all seven paired
  rounds in each configuration for both the no-move and scheduler controls.
  On the mixed fixture, both passes had move lanes. The gate added two
  device-to-host reads and increased the paired median at every width and
  command-buffer setting.
- The matched command-buffers-off controls reached 15.87 accepted mixed
  decisions per second at eight lanes and 33.40 at sixteen. The sixteen-lane
  merge reached 34.62. With command buffers enabled, the matched controls
  reached 7.18 and 14.79 decisions per second on this Radeon.

All six configurations completed full-step replay. The benchmarks used a
Radeon RX 6650 XT, actual `vmap` widths of 4, 8 and 16, a 7,000 MiB RSS
guard, and a disabled persistent compilation cache. Each fixture had seven
alternating timing rounds with one batch in flight. Native trace windows
ran outside those timing rounds. The fresh wide archive builds used four
CPU cores, and the timed replays used two.

Compare each candidate with the control in its own configuration. The
archived four-lane schedules use different surrounding stage implementations.
The fresh wider controls use compact damage and hit finalization with
gated compact status. Width and command-buffer effects on full-step latency
require a matched surrounding schedule.

## Four lanes with command buffers disabled

On the Radeon RX 6650 XT, fusing attempt with the already-merged routing
stage removed two executable submissions, 2,598 kernels and 2,562 named copy
kernels across the two ordinary queued passes. The mixed batch median fell
from 456.2 to 439.5 ms. The merged schedule was faster in six of seven paired
mixed samples, with a median paired saving of 19.7 ms. The observed latency
ranges overlapped.

| Fixture | Move lanes per pass | Control p50 (ms) | Merge p50 (ms) | Gate p50 (ms) |
| --- | --- | ---: | ---: | ---: |
| Mixed | 2, 3 | 456.2 | 439.5 | 483.5 |
| Active status | 2, 3 | 655.0 | 596.6 | 660.9 |
| No moves | 0, 0 | 513.8 | 482.8 | 296.0 |
| One move lane | 1, 1 | 521.8 | 490.3 | 558.5 |
| Scheduler controls | 2, 2, 1, 0, 0, 0 | 1,240.8 | 1,152.9 | 945.1 |

The gate saved 24,692 kernel launches on the no-move batch, including
14,154 named copies. Throughput rose from 7.98 to 13.89 accepted decisions
per second. It also bypassed the move stages on the last three passes in
the scheduler control, which includes Dancer, Baton Pass, a rejected
decision and a terminal lane. It was faster in all seven paired samples
of each fixture. With at least one move on every pass, it added two
device-to-host reads. The median paired cost was 4.1 ms on mixed, 4.4 ms on
active status and 37.7 ms on the one-move fixture.

Both candidates matched all 401 public output leaves across all five
fixtures against the staged control. The fused executable also matched
3,077 routing leaves on each of the first two passes of every fixture.
Its lowering and backend compilation took 20.5 s and 41.5 s. The
compile-and-parity process peaked at 6,071 MiB RSS and the paired replay
at 5,388 MiB. Persistent compilation caching was disabled. Launch counts
come from separate native trace windows, which recorded zero graph launches.

The control uses the previously measured compact damage and hit finalization,
gated status, delayed-hit, switch and recharge stages.
[Control schedule](../compilation/execution.md#combined-replay-and-scaling)

## Four lanes with command buffers enabled

This control uses the original four-lane archive with move selection and
routing compiled together. The mixed trace recorded 694 graph launches
for the control and 692 for the merge. The merge's mixed median was higher,
but the median of paired samples saved 3.1 ms, with four wins in seven
rounds. The no-move gate removed 212 graph launches and six device-to-host
reads in that fixture.

| Fixture | Control p50 (ms) | Merge p50 (ms) | Gate p50 (ms) |
| --- | ---: | ---: | ---: |
| Mixed | 2,144.0 | 2,178.0 | 2,218.0 |
| Active status | 2,267.6 | 2,113.1 | 2,159.2 |
| No moves | 2,052.3 | 1,883.9 | 396.4 |
| One move lane | 2,103.4 | 1,967.1 | 1,958.8 |
| Scheduler controls | 6,066.3 | 5,762.2 | 2,706.3 |

The gate was faster in every paired no-move and scheduler sample in this
configuration. It added two device-to-host reads and left graph launch
counts unchanged in the three fixtures where every pass contained a
move. Active-status and one-move samples were still faster in six of seven
rounds, while mixed samples had a paired median regression of 48.8 ms.

Both candidates matched all 401 public leaves on all five fixtures against
the staged control. The fused stage matched 3,077 routing leaves on each
of the first two passes of every fixture. Its lowering took 21.1 s and
backend compilation took 41.9 s. The compilation process peaked at
4,722 MiB RSS and the replay at 5,420 MiB.
The shell wrapper reported a syntax error after the replay and profiler
finished writing their reports. The completed replay JSON and native
trace files were used for this configuration.

## Eight lanes with command buffers disabled

| Fixture | Control p50 (ms) | Merge p50 (ms) | Gate p50 (ms) |
| --- | ---: | ---: | ---: |
| Mixed | 511.1 | 491.5 | 523.1 |
| Active status | 690.9 | 640.1 | 678.5 |
| No moves | 495.0 | 467.5 | 292.3 |
| One move lane | 491.9 | 470.6 | 530.2 |
| Scheduler controls | 1,365.1 | 1,333.0 | 1,109.8 |

The merge removed 2,598 kernels and 2,564 named copies from the two-pass
mixed trace, with the same 15 device-to-host reads. It won four of seven
mixed timing pairs, with a paired median saving of 0.1 ms despite the
lower marginal median. The active-status and one-move fixtures favored
the merge in all seven pairs.

The gate saved 24,694 kernels on the empty-move fixture. Its paired median
saving was 225.1 ms there and its paired median cost was 12.1 ms on mixed,
where it added two readbacks and won zero of seven rounds.

Both candidates matched all 401 staged output leaves on every fixture.
The merge matched all 3,077 routing leaves on both passes in each fixture.
Independent scalar public-step checks matched all 401 leaves on three
sampled lanes covering two legal switches, a requested replacement and a
move. Full schedule compilation peaked at 4,963 MiB RSS and replay at
4,699 MiB. The fusion took 23.0 s to lower and 41.8 s to compile.

## Eight lanes with command buffers enabled

| Fixture | Control p50 (ms) | Merge p50 (ms) | Gate p50 (ms) |
| --- | ---: | ---: | ---: |
| Mixed | 1,112.3 | 1,100.2 | 1,194.6 |
| Active status | 1,222.3 | 1,155.2 | 1,323.6 |
| No moves | 862.4 | 867.2 | 384.0 |
| One move lane | 1,028.6 | 955.9 | 1,021.7 |
| Scheduler controls | 2,697.3 | 2,565.0 | 2,047.2 |

The merge cut two graph launches from the 529-launch mixed trace. It won
five of seven mixed pairs with a paired median saving of 41.6 ms. The
no-move gate removed 68 graph launches and won all seven pairs, saving
500.9 ms at the paired median. The mixed gate path added two device-to-host
reads and had a 40.7 ms paired median cost.

The enabled and disabled eight-lane traces recorded identical kernel,
named-copy and readback counts for the mixed and no-move fixtures under
each schedule. On this GPU, with the same surrounding stages, the mixed
control took 2.18 times as long with command buffers enabled.
In the single mixed-control trace per mode, the summed duration of
14 `hipStreamSynchronize` calls was 21.75 ms with command buffers off and
119.93 ms with them on. The 529 `hipGraphLaunch` calls summed to 195.24 ms
of host API time. Stream waits can include queued GPU work.

Both candidates matched 401 staged output leaves per fixture. Both passes
of the fusion matched 3,077 routing leaves per fixture. The complete
schedule compile peaked at 4,964 MiB RSS, including 21.7 s to lower the
fusion and 38.4 s to compile it. Replay peaked at 4,811 MiB.

## Sixteen lanes with command buffers disabled

| Fixture | Control p50 (ms) | Merge p50 (ms) | Gate p50 (ms) |
| --- | ---: | ---: | ---: |
| Mixed | 484.7 | 472.8 | 516.8 |
| Active status | 639.9 | 620.0 | 656.9 |
| No moves | 456.1 | 451.0 | 278.5 |
| One move lane | 515.7 | 495.9 | 510.8 |
| Scheduler controls | 1,291.7 | 1,225.1 | 1,037.6 |

The mixed control reached 33.40 accepted decisions per second, up from
15.87 at eight lanes using the same stage implementations. Mixed control
launches increased from 71,432 to 71,556. The merge reached 34.62
decisions per second and removed 2,602 kernels, including 2,560 named
copies. It saved a paired median of 9.0 ms on mixed, with five wins in
seven rounds.

The no-move gate won all seven pairs and removed 24,736 kernels. It
reached 57.57 accepted decisions per second against 34.58 for its control
on the same fixture. On mixed it added two device-to-host reads and had a
32.3 ms paired median cost.

Both candidates matched all 401 staged output leaves on every fixture.
The merge matched all 3,077 routing leaves on both passes of every fixture.
Full schedule compilation peaked at 4,625 MiB RSS and replay at
4,475 MiB. The fusion took 21.0 s to lower and 36.5 s to compile.

## Sixteen lanes with command buffers enabled

| Fixture | Control p50 (ms) | Merge p50 (ms) | Gate p50 (ms) |
| --- | ---: | ---: | ---: |
| Mixed | 1,079.2 | 1,077.6 | 1,134.1 |
| Active status | 1,270.8 | 1,273.0 | 1,292.7 |
| No moves | 930.0 | 864.2 | 390.2 |
| One move lane | 1,000.4 | 947.8 | 1,010.8 |
| Scheduler controls | 2,820.4 | 2,622.1 | 2,074.7 |

The merge removed two of 529 graph launches in the mixed trace and won
five of seven timing pairs, with a paired median saving of 22.6 ms. The
no-move gate removed 68 graph launches and won every pair with a paired
median saving of 544.3 ms. The mixed gate added two device-to-host reads
and had a paired median cost of 28.5 ms.

Kernel, named-copy and readback counts matched the disabled sixteen-lane
traces for both captured fixtures. The same mixed control took 2.23 times
as long with command buffers enabled. Both candidates matched all 401
staged output leaves on every fixture. The merge matched all 3,077 routing
leaves on both passes of each fixture. Full compilation peaked at
4,706 MiB RSS and replay at 4,597 MiB. The fusion took 21.3 s to lower
and 36.2 s to compile.

## Local replay artifacts

`.profiling/staged-move-pipeline/` contains per-configuration compile
reports, the seven paired latency samples, parity counts and native trace
summaries. `run.sh` in that directory takes the command-buffer mode
(`on` or `off`) and the actual `vmap` width. It runs the guard-bounded
benchmark through `tools/benchmark_move_pipeline.py`.
[Scalar oracle](../../.profiling/staged-move-pipeline/scalar-oracle.py) ·
[GPU access](../rocm-gpu-access.md)
