# Compact dispatch and grouped condition events at width eight

The control is the saved combined width-eight staged schedule. It includes
the attempt/routing fusion, queue gates and conditional switch, recharge,
checkpoint and field work. Each comparison uses the original stages for
boundaries outside its candidate.
[Control schedule](staged-gate-matrix-results.md#combined-configuration)
· [Optimization review](codebase-optimization-review.md#unchanged-output-leaves)

Use compact dispatch for further width-eight split-stage experiments. It
improved the paired median on all eight timed fixture and buffer-mode
combinations. Grouped append stays a staged experiment because the
scheduler cost increased in both modes. The joint schedule is available
for replay and improved the condition-heavy paired median in both modes.

## Candidates

- **Compact dispatch** runs the existing checkpoint-gated split callback
  with 288 input leaves and 282 output leaves, down from 952 and 946. It
  returns the live key and battle. The flat adapter builds the retirement
  inputs using the 664 context leaves still held by the caller.
  [Dispatch adapter](../../tools/staged/staged_action_gate_candidates.py)
- **Grouped condition events** replace the 24-row sequential append loop
  with prefix ranks and a fixed-size scatter for changed rows, following
  the existing boost writer. Condition rows retain their order, event
  attribution, actual and apparent slots, and overflow behavior. The
  event schedule rebuilds preparation, queued-action setup, retirement,
  and finish, including the same batch gates as the saved control.
  [Grouped append candidate](../../tools/staged/staged_condition_event_candidate.py)
- **Both** combines those stage replacements in the same schedule.

## Command buffers off

All three schedules matched all 401 public output leaves on the 11 standard
fixtures and the two directed fixtures. Positive paired savings favor the
candidate. Each row uses its own control samples.

| Candidate | Fixture | Control → candidate p50 (ms) | Median paired saving (ms) | Faster pairs |
| --- | --- | ---: | ---: | ---: |
| Compact dispatch | Mixed | 374.5 → 366.4 | 8.7 | 5 of 7 |
| Compact dispatch | No moves | 228.4 → 215.7 | 14.7 | 6 of 7 |
| Compact dispatch | Scheduler | 584.4 → 523.7 | 38.1 | 7 of 7 |
| Compact dispatch | Conditions | 337.2 → 328.9 | 8.4 | 5 of 7 |
| Grouped events | Mixed | 445.7 → 443.2 | 2.5 | 5 of 7 |
| Grouped events | No moves | 272.2 → 279.1 | −9.4 | 3 of 7 |
| Grouped events | Scheduler | 594.6 → 626.6 | −23.1 | 2 of 7 |
| Grouped events | Conditions | 402.3 → 368.1 | 16.1 | 5 of 7 |
| Both | Mixed | 519.8 → 503.1 | 8.4 | 4 of 7 |
| Both | No moves | 270.0 → 259.8 | 16.4 | 6 of 7 |
| Both | Scheduler | 555.2 → 565.1 | −7.9 | 2 of 7 |
| Both | Conditions | 373.4 → 338.3 | 37.7 | 5 of 7 |

The mixed control recorded 58,952 kernels, 25,767 named copies and
29 device-to-host reads in each trace. Compact dispatch removed 1,329
kernels and 1,321 named copies, all in dispatch. Grouped events removed
1,088 kernels, mostly from setup, retirement and preparation, with nine fewer
named copies. The two savings were additive in the combined trace.
All three candidates retained the 29 reads. Peak replay RSS was 6,370 MiB.
[Timing and trace artifacts](../../.profiling/compact-events/off-8)

## Command buffers on

All three schedules again matched all 401 public output leaves on all 13
fixtures. The mixed control medians across the three comparisons ranged
from 845.5 to 857.4 ms with command buffers on and from 374.5 to 519.8 ms
with them off. Use the paired results within each comparison to judge latency.

| Candidate | Fixture | Control → candidate p50 (ms) | Median paired saving (ms) | Faster pairs |
| --- | --- | ---: | ---: | ---: |
| Compact dispatch | Mixed | 857.4 → 824.3 | 27.7 | 7 of 7 |
| Compact dispatch | No moves | 375.1 → 359.7 | 5.6 | 4 of 7 |
| Compact dispatch | Scheduler | 1,066.5 → 1,011.0 | 50.8 | 6 of 7 |
| Compact dispatch | Conditions | 692.0 → 654.4 | 21.7 | 6 of 7 |
| Grouped events | Mixed | 852.2 → 841.1 | −13.3 | 2 of 7 |
| Grouped events | No moves | 373.3 → 371.8 | 2.0 | 4 of 7 |
| Grouped events | Scheduler | 1,003.4 → 1,012.0 | −25.1 | 2 of 7 |
| Grouped events | Conditions | 664.6 → 666.5 | −2.9 | 2 of 7 |
| Both | Mixed | 845.5 → 809.7 | 35.8 | 7 of 7 |
| Both | No moves | 403.7 → 413.4 | −4.4 | 2 of 7 |
| Both | Scheduler | 1,085.7 → 1,012.3 | 55.4 | 6 of 7 |
| Both | Conditions | 675.4 → 658.2 | 27.8 | 6 of 7 |

Mixed kernel, named-copy and read counts matched the corresponding
buffers-off counts. Compact dispatch retained 512 mixed graph launches.
Grouped events and the joint schedule reduced that count to 286. The
grouped schedule's latency varied by fixture despite the launch reduction.
Peak replay RSS was 6,554 MiB.
[Timing and trace artifacts](../../.profiling/compact-events/on-8)

## Build and stage validation

Every cold build passed the saved-stage comparisons in both modes. The
peak RSS values cover compilation, archive loading and parity checks.

| Stage | Saved calls per mode | Verified output leaves per call | Backend seconds off / on | Peak build RSS MiB off / on |
| --- | ---: | ---: | ---: | ---: |
| Compact dispatch | 26 | 946 | 41.8 / 34.8 | 3,256 / 3,319 |
| Preparation | 11 | 299 | 53.3 / 46.5 | 3,369 / 3,401 |
| Queued-action setup | 11 | 953 | 4.1 / 3.6 | 1,416 / 1,432 |
| Retirement | 26 | 299 | 15.4 / 15.4 | 2,110 / 2,128 |
| Finish | 11 | 298 | 106.6 / 97.0 | 5,304 / 5,423 |

Thirteen focused CPU checks passed with JIT enabled and pytest's
default persistent cache. The checks cover empty, sparse and full
condition changes, fixed-capacity append and overflow, Illusion slot
attribution, compiled `vmap` and `scan`, existing condition and boost
event order, and Teraform Zero's weather and terrain events.
After moving the grouped append into the staged tool, a CPU check compared
it with the sequential oracle under `jit`, `vmap` and `scan`. All four
event stages lowered with the grouped implementation, and each lowering
restored the production callbacks afterward.
[Scalar event tests](../../unit_tests/battle/test_condition_events.py)
· [Batched event test](../../unit_tests/batched/test_batch_condition_events.py)
· [Teraform Zero integration test](../../unit_tests/battle/test_ogerpon_tera.py)

## Measurement method

Each stage builds in a fresh process with persistent compilation caching
disabled. Full-step replay warms both schedules and alternates seven
synchronized samples with one batch in flight for mixed, no-move,
scheduler and condition-heavy fixtures. Native kernel, named-copy,
readback and graph counts come from a separate profiled invocation.
The runs use the Radeon RX 6650 XT, four pinned cores and the 7,000 MiB RSS
guard. The two command-buffer settings use separately built archives.

Per-stage checks compare the full original stage output tree after the
candidate adapter is applied. The full-step checks compare all 401 public
leaves, including PRNG keys and ordered events. The directed Instruct case
also checks the repeated move sequence. The directed condition case checks
both action changes and end-of-turn Gravity expiry and compares the staged
result against the scalar public step.

Local reproduction uses the [ROCm access procedure](../rocm-gpu-access.md)
and the staged benchmark script. The script reuses the control archives
under `.profiling/staged-gate-matrix` and writes candidate archives,
JSON timings and native traces under `.profiling/compact-events`.

```bash
JAX_PLATFORMS=cpu .venv/bin/python -B tools/benchmark_compact_events.py oracle --buffers on
bash .profiling/run-compact-events.sh off on
```

[Benchmark runner](../../tools/benchmark_compact_events.py)
