# Ninjax GPU optimization handoff · 26 December 2026

## Resume here

The latest RTX 4090 run finished. Runpod reported pod `88rmqeb4wjb2wq` as
`EXITED`. Results and the compilation cache are local. No new deployment
is requested. **Next, prepare a same-host regression test followed by a
width sweep.** These are proposals. Neither batch has been prepared or run.

Maximize sustained **accepted decisions/s** in continuously replenished
Gen 9 random singles battles. Include policy, replacement, synchronization,
recovery and final drain. Count a recovered decision once. Report steady
throughput separately, then setup, compilation or cache load, warmed timing,
and whole-session wall time. Keep battle semantics and PRNG streams unchanged.

Work from the Ninjax repository root. Read AGENTS.md and docs/README.md.
The checkout includes uncommitted engine, runner and documentation work.
Preserve it. Archive exact sources and hashes, including new files, before
changing variants. A checkout of HEAD alone may omit the implementation.
Use the project environment, keep local concurrent test memory under 8 GB,
and preserve JIT, vmap and scan compatibility. The local guard does not
apply to pod builds. Check actual pod RAM and VRAM separately.

## What changed and what worked

Early screens used repeated fixtures. Their rates cannot predict training
throughput. All rates below count accepted decisions/s, rounded to integers.

| Experiment | Evidence and decision |
| --- | --- |
| Width and scheduling, Phases 1–2 | Releasing intermediates reached 20,894 at width 20,480. In a separate matched screen, fusion reached 22,891 vs 22,499 control. Donation reached 22,682. Scalar stats and hybrid were essentially flat. |
| Event traffic, Phase 3A | At 20,480 lanes, 128 to 32 event slots raised 21,098 to 43,722. Disabling events reached 57,800 as a diagnostic only. |
| Packed events, Phase 3B | At the same width, 128 plain / packed gave 21,245 / 28,457. At 32 slots the pair gave 45,898 / 49,246. Keep packed 32 with overflow rerun. |
| Random team bank and event study | 10,543,914 decisions across 180,224 games. Median 6 events, p99 11, maximum observed 26. Counts above 16 / 24 / 32 were 1,246 / 5 / 0. This is empirical coverage. Preserve the original state, actions and keys for recovery. Never accept truncation. |
| Continuous replacement, Phases 4–5 | Phase 4 fixtures reached 52,650 at 20,480, continuous games 16,010 at 24,576. Phase 5 control reached 15,917. Preinitialization reached 17,849 excluding construction and 14,185 including it. Narrow drain reached 16,248 but required 654 s extra compilation. |
| Damage, 6A and 6A.2 | In the 24,576-lane batch 80 replay, A2-1024 reduced median latency from 1,300 to 1,159 ms. A7 moved gating and continuation handling onto the device. Its full-run benefit varies by workload and host. |
| Shared runner and persistent cache | Compatible cases reuse compiled stages and reset state between cases. Different representations run in separate processes. Cache reuse affects startup substantially. Measure actual hits. |

**A0** uses the shared full-width damage loop. **A7-1024** skips empty damage
passes, runs the first hit at full width, gathers lanes needing further hits,
runs the continuation at width 1,024 and merges results before finalization.
It falls back to full width above capacity. This capacity is independent of
the 32 event slots. Track both overflow types separately.

### Phase 6C and catalogue comparison

RTX 4090, width 16,384, packed 32. Steady covers 160 full batches
(2,621,440 decisions). Complete covers 98,304 games, 433 batches,
5,742,940 decisions and 80.95% active lanes. Single measurements per case.

| Session and representation | Steady A0 | Steady A7 | Complete A0 | Complete A7 |
| --- | ---: | ---: | ---: | ---: |
| 6C control | 16,446 | 16,291 | 13,198 | 14,310 |
| 6C int8 stat effects | 17,750 | 16,620 | 13,811 | 14,711 |
| 6C byte-packed saved moves | 16,638 | 16,236 | 12,957 | 14,058 |
| 6C combined | 18,594 | 17,288 | 14,535 | 15,721 |
| 6C deduplicated routing | 18,651 | 21,668 | 16,652 | 19,370 |
| Later pod, same routing option | 15,800 | 13,971 | 11,446 | 11,504 |
| Later pod, routing + catalogue | 20,893 | 18,966 | 14,299 | 16,001 |

Routing reconstructs identical
outputs and preserves distinct rollback states. It gained 35.4% over 6C
control on complete A7. Stat packing gained 2.8%, saved packing lost 1.8%.
The saved codec still carries snapshots, leaves 48 live records untouched
and adds conversion work. Its precise kernel cost was not isolated.

**Use routing + catalogue as the experimental baseline.** The catalogue is
opt-in. It replaces 48 live and 11 saved records with 13-byte slots plus a
shared immutable lookup table (689 rows in the captured sample, including
synthetic entries). Keep private row keys distinct from public move IDs.
The sampled GPU screen matched semantic fields on 128 lanes each at batches
0, 80 and 250. Complete action and length checks passed with zero event
replays. Neither check proves every state leaf on every turn or exercises
all rare mechanics. A 128-lane replay cannot overflow A7-1024. The runner
now checks the compiled output tree size (401 vs 356 leaves). The initial
catalogue attempt hit the old hardcoded check. Use the corrected rerun.

### Memory and the unexplained slowdown

| Metric | Earlier routing | Later routing | Later catalogue |
| --- | ---: | ---: | ---: |
| State bytes/lane, excluding shared table | 42,392 | 42,392 | 6,311 |
| Sampled GPU peak GiB | unavailable here | 17.05 | 2.87 |
| Peak host RSS MiB | 9,869 | 14,224 | 13,186 |
| Setup s | 2.65 | 2.95 | 22.03 |
| Baseline build/load s | 319 | 1,070 | 1,072 |
| Cache hits / misses | 13 / 1 | 2 / 14 | 1 / 14 |
| Session wall s | 1,558 | 3,367 | 3,024 |
| Complete A7 timed s | 296.5 | 499.2 | 358.9 |
| Refill s | 73.6 | 104.7 | 32.4 |
| Remaining timed s | 222.9 | 394.5 | 326.5 |
| Median / p95 batch ms | 775 / 851 | 1,268 / 1,419 | 878 / 1,029 |

The catalogue saved 85.1% of lane storage and 83.2% of sampled GPU memory.
Complete A7 gained 39.1% on the same pod. Of 140.3 s saved, 72.3 came from
refill. The later routing control itself fell 40.6% against 6C. About 85%
of its extra time was outside refill. Catalogue still trails 6C by 17.4%.
Even free refill would yield only about 17,590/s. Matching 6C at current
refill cost requires cutting remaining time by about 19%.

Approximate complete A7 GPU busy samples fell from 34% to 30% and power
from 101 to 78 W on the later pod. Three-second samples can miss peaks and
include allocator reservations. They do not measure occupancy or bandwidth.
Different hosts and shared code changes confound the historical comparison.
Cache misses explain startup costs. The warmed slowdown remains unresolved.
No latest kernel trace establishes CPU, dispatch or gather costs.

## Proposed work in priority order

1. **6D.1, isolate the regression.** Recover the exact 6C source from archived
   inputs and verify source hashes first. If unavailable, label reconstruction
   explicitly. On one 4090 compare historical routing, current routing and
   current catalogue at 16,384 with matched compiler, bank, A0 and A7.
   Repeat a reference at the end to detect drift. Record CPU quota, clocks,
   launch gaps, syncs, PCIe, GPU clocks, memory and per-stage times. Capture
   short warmed traces outside timing. If both routing builds agree, investigate
   host effects. If they diverge, isolate shared engine and runner changes.
2. **6D.2, scale catalogue width.** Try 16,384, 24,576, 32,768, 49,152 and
   65,536. Consider 98,304 only with measured headroom. Stop on a sustained
   plateau or memory pressure. Validate bank and reference coverage first.
   Generate more matched games for full steady windows if needed. Keep the
   original complete suite separate and report active fractions and drain.
   Do not extrapolate safe capacity from a single memory measurement.
3. **Reduce dispatch costs if traces warrant it.** Test fewer host reads,
   adjacent stage fusion and safe state donation individually. Earlier fusion
   and donation screens do not establish a win on the catalogue workload.
4. **Inspect catalogue materialization.** Compiler temporary MiB rose from
   83 to 369 in A0 damage, 3 to 121 in finish and 12 to 89 in retire.
   Attempt-route output shrank from 3,171 to 476 MiB but still carries
   multiple states. Inspect HLO and gathers before caching selected fields
   or pruning rollback copies. Buffer estimates are not measured traffic.
5. **Retune A7** against A0 at the best widths with 512, 1,024, 2,048 and
   4,096 slots. Record continuation counts and fallback frequency.
6. **Deferred** work includes 6B sparse queues after pass two, action grouping,
   specialization of merged common and rare paths, further state packing and
   refill scheduling. Preserve queue order, non-move work and lane identity.
   Revisit CPU recovery only if real overflow counts justify the cost.

## Runpod procedure for the next conversation

1. Prepare locally before renting. Dry-run the case manifest, run focused
   tests, verify archive hashes and compare bank and reference manifests.
   Check the current Runpod skill and connected tools for live stock, rate,
   CUDA 13 compatibility and lifecycle operations. Use an RTX 4090. Ask
   before substituting hardware unless the current request allows it.
   Follow current billing and upload authorization. Never embed secrets.
2. Use the reusable Linux AMD64 image, clean source overlay, team bank,
   reference trajectories, replay captures and a separate trusted cache.
   Local paths are listed below. Exclude compiled files, credentials and
   profiling data from source and image. Allow disk for extraction and export.
3. Use direct SSH with the mapped TCP port and verified host key. The local
   identity is `~/.ssh/runpod`. Register only its public key. Use SSH/SCP
   for shell and transfer. Verify remote SHA-256 before extracting. The last
   run used a compatible Python 3.14 base and extracted runtime packages from
   saved Docker layers. Check the image manifest first. The old layer offset
   is image-specific. Extracting just the outer tar does not install the image.
4. Check GPU, JAX backend, disk, cache and source hashes. Run parity first,
   routing then catalogue against routing. Use a fresh process per schema.
   Keep one shared runner per compatible group. Use the settings below.
5. Launch detached with per-case logs, phase marker, PID and exit status.
   Sample memory, utilization, clocks and power. Check compact status every
   5–10 minutes during compilation, sooner near completion or failure.
   No routine progress summaries unless requested. Report material blockers
   or cost decisions. Keep full logs on disk.
6. Verify expected cases, parity, decisions, fallback counts and exit status.
   Preserve partial failures. Download results and cache separately, verify
   local checksums, stop the specific pod promptly and confirm EXITED through
   Runpod. Disclose retained billable storage. Report results and local paths.
   Do not leave a paid pod idle awaiting analysis.

### Reproduction settings and evidence

From the repository root, paths below are local artifacts outside version
control. The latest `prep/launch.sh` is a historical bootstrap example.
Rebuild from current source with the validation fix. Do not replay the
original unpatched source archive alone.

- Docker archive: `.profiling/phase-six-a/image/ninjax-phase6a.tar`
- Bank and reference: `.profiling/event-study/launch/event-bank.tar.gz`
  and `.profiling/phase-four/reference.tar.gz`
- Latest launch, captures and source inventory: `.profiling/catalogue-4090/prep/`
- Cache and completion record: `.profiling/catalogue-4090/results/{cache.tgz,completion.json}`
- Compare `.profiling/{phase-six-c-parity,catalogue-4090}/results/results/performance/<case>/`
  using comparison.csv, session.json, manifest.json and source-hashes.json.
  Sibling parity directories hold sampled comparisons. Latest usage.csv is
  in the parent results directory.
- Earlier evidence: `.profiling/cuda-phase-*/`, `.profiling/event-study/analysis.json`,
  `.profiling/phase-{four,five,six-a}/results/`.

After bootstrap, from the clean remote source directory, preserve the CUDA
settings and set these before importing JAX or Ninjax. The following
reproduces the latest comparison, not a ready-made wider sweep.

```bash
export JAX_ENABLE_COMPILATION_CACHE=true JAX_COMPILATION_CACHE_DIR=/workspace/cache/jax
export JAX_PLATFORMS=cuda,cpu
export XLA_FLAGS=--xla_backend_extra_options=xla_cpu_small_while_loop_byte_threshold=65536
export XLA_PYTHON_CLIENT_PREALLOCATE=false XLA_PYTHON_CLIENT_ALLOCATOR=default
export NINJAX_BENCH_PACKED_EVENTS=1 NINJAX_BENCH_EVENT_CAPACITY=32
export NINJAX_COMPACT_ROUTING=1 NINJAX_COMPACT_STAT_EFFECTS=0
export NINJAX_COMPACT_SAVED_MOVES=0
set -euo pipefail
out=$(mktemp -d /workspace/comparison-XXXXXX)
mkdir -p "$out"/{parity,performance}
for phase in parity performance; do
  for variant in routing catalogue; do
    export NINJAX_SHARED_MOVE_CATALOGUE=0
    args=()
    if [[ $variant == catalogue ]]; then
      export NINJAX_SHARED_MOVE_CATALOGUE=1
      args=(--reference "$out/parity/routing")
    fi
    if [[ $phase == parity ]]; then
      python -u -m tools.phase_six_c_replay --snapshots /workspace/capture \
        --output "$out/parity/$variant" "${args[@]}"
    else
      python -u -m tools.phase_six_a --bank /workspace/bank \
        --reference /workspace/reference --cache /workspace/cache/jax \
        --output "$out/performance/$variant" --width 16384 \
        --mode validate --both-windows --compact 1024 --case A7 --execute
    fi
  done
done
```

The validation runner includes A0. Check the effective settings and case
list in its manifest. See the [Runpod runbook](runpod-test-preparation.md)
for packaging, monitoring and checksum commands and the [optimization plan](optimization-plans.md)
for deferred experiments.
