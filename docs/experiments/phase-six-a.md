# Phase 6A experiment setup

The [optimization plan](../optimization-plans.md#phase-6a--damage-and-secondary-effects)
defines the experiment and decision criteria. The Phase 5 figures are historical.
Use A0 from the same session as the comparison for every candidate.

The following screens are historical. For current end-to-end testing use
the [catalogue comparison and handoff](../gpu-handoff.md).

## Phase 6A.2 launch

Use the [Runpod preparation procedure](../runpod-test-preparation.md) through
the GPU preflight. Use the Phase 6A image with the fresh 6A.2 overlay.
From the extracted source root, substitute this command for the old screen.

```bash
run=$(mktemp -d /workspace/results/phase-six-a2-XXXXXX)
export run
nohup bash -c '
  bash tools/run_phase_six_a2.sh "$run" --execute
  status=$?
  echo "$status" > "$run/exit-status"
  exit "$status"
' > "$run/run.log" 2>&1 < /dev/null &
echo "$!" > "$run/pid"
```

Omit `--execute` to print both manifests without running JAX. The wide dry
run lists every possible challenger. The actual wide run reads the screen's
`finalists.json`. Use a fresh directory for each execution.

| Case | Change relative to A2-1024 |
| --- | --- |
| A0 | Production shared damage loop |
| A2-256 | Smaller continuation buffer with the original full-route fallback |
| A2-1024 | First hit at full width, compact continuation, full finalization |
| A6-1024 | Host checks for an entirely empty damage pass before the first hit |
| A7-1024 | One device program gates damage, indexes and gathers continuations, handles overflow and finalizes |
| A8-1024 | Gather all damage-eligible lanes for finalization at width 16,384, skip empty passes at finalization and use full finalization above capacity |

At width 24,576, compare every leaf against A0 and interleave seven timed
steps at batches 0, 80 and 250. Trace only A0, A2-1024, A6 and A7 at batch
80. Save coordinates, diagnostics and secondary operands. Omit full snapshots.
A7 bundles multiple changes, so a win warrants isolating their contributions.

Reuse the screen executables for A0, A2-1024 and the fastest A6–A8 case
if it beats A2-1024 on batch 80 median latency. Repeat those finalists at
28,672 in a new process. At both widths measure 160 fully occupied calls
and all 98,304 games through drain. Compare accepted decisions/s within
each window using `validated-rollouts.json`, excluding the capture control.
Check trajectory parity, replay counts, p95 latency, memory and cache events.

Finally replay all captured secondary samples together at width 4,096
with S0 and S1–S3 at capacity 1,024. Check padded S0 against unpadded
chunks of up to 512 real lanes, overlapping the last chunk when necessary.
Padding still costs device work. Compare candidates within each sample.
Verify the exit status, both sessions, four traces and secondary report
before following the cache export, result verification and shutdown steps.

## Damage screen

Use the [CUDA test image](cuda-width-sweep.md) with the current source
overlay and a CUDA 13 compatible NVIDIA driver for the RTX 4090 run.
Reuse the Phase 4 `/workspace/bank` and `/workspace/reference` mounts and
provide a writable cache mount. The team bank must match the Phase 4
reference manifest. Local defaults point to the existing bank and
reference under `.profiling`.

```sh
python -m tools.phase_six_a --output .profiling/phase-six-a/screen
python -m tools.phase_six_a --output .profiling/phase-six-a/screen \
  --save-snapshots --diagnostics --execute
```

The first command prints the manifest. The second regenerates the 98,304-game
seeded refill workload and intercepts batches 0, 80 and 250 by default. Batches
80 and 250 match the full and draining capture coordinates from Phase 5.
Specify additional indices with `--capture`. Each capture is replayed before the
control advances, so variants share the exact pre-step state, keys, legal
masks and actions. `--save-snapshots` writes trusted local pickle snapshots in
addition to the game and decision coordinates.

| Case | Executable under test |
| --- | --- |
| A0 | Current optimized schedule and shared early-exit damage loop |
| A1 | Dedicated single-hit executable for damage passes containing only single-hit moves |
| A2 | Shared first attempt, compact continuation using the exact live predicate, then full-width finalization |
| A3 | Dense masked single-hit group plus compact multi-hit group routed before damage |
| A4 | Shared early-exit loop with four additional action-level fields removed from the loop carry |
| A5 | A4 combined with the selected mixed-batch specialization. It defaults to A2 and accepts `--a5-base A3` |

A2, A3 and A5 use capacities 256, 1,024 and 4,096. The count readback,
gather, compact execution and scatter are inside the warmed whole-step
measurement. When the selected count exceeds capacity, the whole damage
stage uses A0. A1 uses A0 on mixed passes. Exact parity checks compare all
output leaves, including keys and the ordered packed events.

Diagnostic replay records exact hit-loop cursors, outcomes, sampled target
counts, exit flags, metadata categories, and damage/status eligibility.
These measurements are collected separately from synchronized timing samples.
Add `--profile` for separate Perfetto captures with the staged queue audit.
Use a CUDA profiler on specific captures to attribute copy traffic or kernel
time. The harness records stage-level spans. Per-hit hardware counters
require a separate instrumented capture. Sampled GPU activity describes
device utilization.

On the CUDA pod, point the same runner at the mounted input and cache paths.

```sh
python -m tools.phase_six_a --bank /workspace/bank --reference /workspace/reference \
  --cache /workspace/cache/jax --output /workspace/results/phase-six-a \
  --diagnostics --save-snapshots --secondary-inputs 4096 --execute
```

## Continuous validation

Select finalists after screening. Include their control at each full width.
These commands validate A2 at compact width 1,024 if it wins the screen.

```sh
python -m tools.phase_six_a --mode validate --case A2 --compact 1024 \
  --steady-batches 160 --output .profiling/phase-six-a/steady --execute
python -m tools.phase_six_a --mode validate --case A2 --compact 1024 \
  --output .profiling/phase-six-a/complete --execute
```

Validation resets the seeded bank, battle and policy streams, and counters for
each trial. It reuses the unchanged control schedule and charges policy
selection, readback, immediate replacement and packed-32 overflow recovery to
the rollout. It compares game and decision coordinates, chosen actions,
transformations and recovered event counts with the Phase 4 reference. The
finite suite also checks game lengths. The steady window must stay fully
occupied. Repeat at a different full width with `--width`.

The output includes an effective configuration manifest, source fingerprints,
Git changes where available, cache counters, compile stage measurements,
warmups, raw timing samples, parity results and a comparison CSV. Reuse the
persistent cache in compatible sessions with `--cache`. Set
`JAX_EXPLAIN_CACHE_MISSES=true JAX_LOG_COMPILES=true` and retain the process log
when diagnosing missing cache entries.

## Secondary screen

The secondary probes isolate the nested hit effect loop. S0 invokes production.
S1 handles the first rolled slot at full width and compacts the rest. S2
compacts every slot. S3 separates exceptional target callbacks (the
boost-dependent effects, Sparkling Aria and restrictions) from the ordinary
recipient effects. All three preserve the roll order, target eligibility
snapshot, and user effects after the target callback.

```sh
export JAX_ENABLE_COMPILATION_CACHE=true
export JAX_COMPILATION_CACHE_DIR="$PWD/.profiling/jax-cache"
export NINJAX_BENCH_PACKED_EVENTS=1 NINJAX_BENCH_EVENT_CAPACITY=32
python -m tools.benchmark_phase_six_secondary --width 24576 \
  --capacity 256 1024 4096 --triggers 2 \
  --active-lanes 0 1 256 257 1024 1025 4096 4097 \
  --output .profiling/phase-six-a/secondary.json
```

For realistic operands, add `--secondary-inputs 4096` to the damage screen.
It optionally saves up to 4,096 sampled damage lanes per pass, retaining the
actual post-hit state, RNG key and eligibility for lanes that invoke the
secondary callback on their first hit. Pass a saved `secondary-N.pickle` to
the secondary driver with `--snapshot`. This measures the secondary component
and reports its triggered slot distribution for the sampled first hits.
Later-hit distribution and whole-step secondary timing still require a
nested hit staging boundary.

## Launch on a future Runpod

Follow the [post-6A operating defaults](../runpod-test-preparation.md#operating-defaults-after-phase-6a)
for shared compilation, selective profiling, cache export and verified shutdown.

1. From the repository root, load the prepared archive with
   `docker load -i .profiling/phase-six-a/image/ninjax-phase6a.tar`.
   To build from a later checkout, use
   `docker build --platform linux/amd64 -t ninjax-cuda-test:phase6a .`.
2. To make the image available to Runpod, select an approved private registry
   repository, authenticate to it, and run the following on the Docker host.
   Set `IMAGE` to the full registry/repository:tag for this build.

   ```sh
   docker tag ninjax-cuda-test:phase6a "${IMAGE:?set the private image reference}"
   docker push "$IMAGE"
   ```

3. In Runpod, deploy one RTX 4090 with a CUDA 13 compatible driver. Enter
   the private image as `registry/repository@sha256:...` using the digest
   printed by the push, and select its read-only registry credential. Use the
   image's default command (`sleep infinity`). Mount persistent storage at
   `/workspace` and stage the matching Phase 4 bank and reference in
   `/workspace/bank` and `/workspace/reference`. Allow room for snapshots,
   compilation cache and results. Use a pod command session with shell access.
4. In the container, verify the device and launch the damage screen. Choose a
   fresh run directory each time. The log and exit status survive disconnection.

   ```sh
   cd /opt/ninjax
   nvidia-smi -L
   export JAX_PLATFORMS=cuda
   python -c 'import jax; print(jax.devices())' || exit 1
   export JAX_ENABLE_COMPILATION_CACHE=true
   export JAX_COMPILATION_CACHE_DIR=/workspace/cache/jax
   mkdir -p "$JAX_COMPILATION_CACHE_DIR"
   export RUN=$(mktemp -d /workspace/phase6a-XXXXXX)
   echo "$RUN"
   nohup sh -c '
     python -m tools.phase_six_a --bank /workspace/bank \
       --reference /workspace/reference --cache "$JAX_COMPILATION_CACHE_DIR" \
       --output "$RUN/screen" --save-snapshots --diagnostics \
       --secondary-inputs 4096 --execute
     echo "$?" > "$RUN/exit-status"
   ' > "$RUN/run.log" 2>&1 < /dev/null &
   ```

5. Inspect `run.log` and `exit-status` in the printed directory. A zero exit
   status indicates the damage command finished successfully. Run the
   secondary screen above on the same pod with its output under the run
   directory, supplying the captured snapshot for each realistic replay.
   Retrieve logs, manifests, parity results and timings before stopping the pod.
   Retained volumes may continue to incur storage charges.

## Phase 6A.2 memory recovery

The first 24,576-lane run completed the opening screen but exhausted GPU
memory at batch 80. A platform-allocator retry also exhausted memory.
The launch script now defaults to screening at 16,384 lanes and validation
at 20,480 lanes. These defaults supersede the widths in the launch plan above.
Override them with `NINJAX_SCREEN_WIDTH` and `NINJAX_VALIDATION_WIDTH` only
when the memory budget has been verified. The script selects the default
allocator, disables preallocation and retains the persistent compilation cache.

The screen transfers its parity reference to host RAM before executing
candidates, releasing that full GPU output. All leaf comparisons remain exact.
The same six cases, three captures, selected profiler traces, finalist criteria
and two continuous validation windows remain scheduled. Results at these
widths require their own matched controls. GPU memory safety remains to be
verified on a pod.
