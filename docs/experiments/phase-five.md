# Phase 5 experiments

These instructions reproduce Phase 5. For future tests follow the
[shared runner and compilation defaults](../../AGENTS.md#tests-and-compilation).

Run each GPU case once in a fresh process with command buffers enabled and the
persistent compilation cache disabled. Use the existing CUDA test image and
overlay the Phase 5 source at its working directory. Mount the Phase 4 team
bank and reference file set at `/workspace/bank` and `/workspace/reference`.
The runner verifies the bank manifest and compares recorded decisions with the
reference by game ID and decision number.

| Case | Measurement |
| --- | --- |
| control | Repeat the full Phase 4 refill run at width 24,576. |
| steady-16384, steady-20480, steady-24576, steady-28672 | Measure the first 160 fully occupied batch calls, including replacement and excluding the finite workload drain. The runner fails if any measured batch is underfilled. |
| pool | Initialize replacement battles ahead of time, store them on the host, and transfer the selected states during refill. Report throughput with and without pool construction. |
| narrow-tail | Compact into width 8,192 once the bank is exhausted and the live count fits. Save the narrow compile report separately and retain game and decision coordinates for parity. |
| profile | Capture batches 80 and 250 at width 24,576, representing a full batch and the drain. Save annotated Perfetto traces, queue pass decisions, eligible move lane counts where available, and diagnostic policy, readback and refill timings. |

The profile case introduces synchronization and diagnostic host reads. Use the
control and steady cases for throughput. Stage annotations and queue pass counts
are available, while internal multi-hit loop iterations still need separate
instrumentation. The narrow-tail rate excludes compilation of its second width.
Check `compile-tail.json` when assessing the one-off cost.

Print the manifest or start the cases from the repository root in the image.

```sh
python -m tools.phase_five --output /workspace/results/phase-five
python -m tools.phase_five --output /workspace/results/phase-five --execute
```

Repeat `--case LABEL` to select a subset. Use a fresh output directory for every
execution. The manifest, per-case logs, comparison CSV, parity traces, summaries
and profiler captures are saved under that directory.

Use the saved Phase 4 refill trace to screen action grouping on the host.

```sh
python -m tools.phase_five_grouping PATH_TO_REFILL_TRACE --output grouping.json
```

The screen estimates padding and exposure to action categories across grouped
chunks. It excludes sorting, state movement, and execution cost. Treat the
result as a way to pick candidates for a future GPU grouping experiment.
