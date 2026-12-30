# Phase 6F results and next experiments

**Promote status compaction at 8,192 lanes to the next benchmark baseline.**
Keep packed 32, the catalogue and A7-1024. Retain full-width status as
the fallback and paired control. Validate the intended deployment width
before changing routine defaults. No other 6F change earned promotion.

## Evidence and comparison

One RTX 4090, 12 host vCPUs, seed 904200. The [experiment plan](phase-six-f.md)
ran to completion in 16,024 s. All 18 complete windows matched the 98,304
games and 5,742,940 reference decisions. The 18 separate steady windows
ran 40 batches from the extended reference. The nine GPU captures reported
no gaps in profiling data. Both downloads passed SHA-256 and content
checks. Runpod reported EXITED for aat8noxmt893km.

The performance denominator is the earliest timed start to latest finish
across workers. F1 runs two workers and F4 three, each at 32,768. Complete
and steady cover different game mixes. Each cell below gives accepted
decisions/s. Percentages compare to the arithmetic mean of opening and
repeat rates in the same process, layout and window. The restart is a
sensitivity check with a fresh process. Packed 24 also needed its own process.

| Change | F1 complete | F4 complete | F1 steady | F4 steady |
| --- | ---: | ---: | ---: | ---: |
| Opening control | 33,628 | 34,214 | 54,644 | 58,071 |
| Pending Substitute event | 33,706 (−1.3%) | 33,812 (−0.4%) | 49,715 (−9.8%) | 61,716 (+4.7%) |
| Narrow A7 carry | 35,111 (+2.8%) | 34,687 (+2.2%) | 55,136 (0.0%) | 62,783 (+6.5%) |
| Narrow stat scan | 33,636 (−1.5%) | 33,664 (−0.9%) | 55,167 (+0.1%) | 59,682 (+1.2%) |
| **Compact status** | **38,119 (+11.6%)** | **38,413 (+13.1%)** | **57,969 (+5.1%)** | **67,215 (+14.0%)** |
| Deferred refill fence | 34,562 (+1.2%) | 33,546 (−1.2%) | 55,311 (+0.3%) | 61,109 (+3.6%) |
| Repeat control | 34,697 | 33,692 | 55,627 | 59,846 |
| Packed 24 | 24,445 (−28.4%) | 22,303 (−34.3%) | 22,055 (−60.0%) | 17,736 (−69.9%) |
| Restart control | 35,967 | 35,065 | 59,294 | 63,724 |

Compact status saved 18.4 seconds against the opening F4 full run
(167.9 to 149.5 s). Against restart it still gained 9.5% F4 complete,
6.0% F1 complete and 5.5% F4 steady, but lost 2.2% F1 steady.
Restart controls beat the bracket means by 3.3–8.1%. One observation
per candidate and fixed order leave uncertainty about small effects.
F4 beat F1 by only 0.8% on complete compact status. Prefer F4 for sustained
work and retain F1 for comparison. Width 65,536 was not tested here.

## What changed on the GPU

Two fully occupied batches per worker, iterations 30 and 31, give 196,608
F4 decisions per capture. Correlation IDs associate GPU events with the
enclosing host launch stage. Durations below sum device events, including
overlap. They cannot be added to unprofiled elapsed time.

| F4 capture | Kernel ms | D2D ms | D2D GB | Profile idle | Graph coverage |
| --- | ---: | ---: | ---: | ---: | ---: |
| Control | 2,185 | 1,022 | 618.5 | 45.9% | 99.76% |
| Pending event | 2,149 | 1,006 | 618.5 | 45.9% | 99.75% |
| Narrow hits | 2,317 | 1,073 | 618.5 | 44.3% | 99.77% |
| Narrow stat | 2,167 | 1,019 | 618.5 | 49.1% | 99.76% |
| Compact status | 1,851 | 881 | 501.6 | 53.4% | 99.70% |
| Defer refill | 2,191 | 1,026 | 618.5 | 45.9% | 99.75% |
| Packed 24 | 1,841 | 835 | 496.9 | 53.5% | 99.71% |

| Stage | Control ms | Compact ms | Compact kernel ms | Compact D2D ms | Share of compact device time |
| --- | ---: | ---: | ---: | ---: | ---: |
| Damage | 1,049 | 1,052 | 750 | 301 | 38.5% |
| Finish | 368 | 370 | 256 | 113 | 13.5% |
| Status | 729 | 247 | 158 | 89 | 9.0% |
| Prepare | 178 | 179 | 127 | 52 | 6.5% |
| Dispatch other | 163 | 164 | 109 | 55 | 6.0% |
| Attempt route | 162 | 163 | 89 | 74 | 5.9% |
| Finalize hit | 159 | 160 | 115 | 45 | 5.8% |
| All stages and unattributed | 3,209 | 2,734 | 1,851 | 881 | 100% |

Status time fell 66%. Its selection kernels fell from 244 to 25 ms and
its D2D bytes from 166 to 49.6 GB. The stage explains essentially the
entire net saving. Kernel count actually rose from 748,348 to 749,488,
graph launches from 6,960 to 6,980 and D2D copy count from 364,318 to
372,698. Smaller operations mattered more than fewer launches.

Across compact F4, kernel names containing select_fusion totaled 712 ms,
scatter 730 ms and gather 254 ms. These name filters can overlap.
Explicit D2D copies alone took 32.2% of device time, about 2.55 MB of
copies per decision versus 3.15 MB before. This excludes reads and writes
inside kernels. H2D was 7.18 MB across 933 transfers and D2H 4.52 MB
across 697 transfers, together about 2.5 ms. Small synchronous reads can
still force dependencies. PCIe bandwidth is a low priority.

Unprofiled F4 complete utilization was 92.0% in both cases. Memory activity
fell from 66.2% to 61.1% and power from 188 to 178 W. Estimated GPU energy
fell from 5.51 to 4.63 mJ/decision. F4 steady utilization fell from 82.9%
to 77.3% while throughput rose. F1 compact measured 81.1% complete and
74.0% steady. These are sampled activity measures, not SM occupancy or
fraction of theoretical bandwidth. In the compact trace just 66 ms of
3,127 ms idle occurred within a single correlated launch. Profiler overhead,
queue waits and host scheduling all affect gaps. The trace does not prove
that 53% of normal execution is recoverable. Avoid blanket graph recapture.

## Remaining constraints

1. **Damage and continuation.** Damage still spent 241 ms on selections
   and moved 148 GB by D2D. The two largest surviving graph IDs, 4634 and
   4640, took 237 and 148 ms over 108 launches each. Their pattern resembles
   the [6E continuation graphs](phase-six-e-graph-audit.md). Verify source
   and shape before attributing all that time to continuation. Narrowing
   the carry raised sampled damage time to 1,227 ms and left its compiler
   temporary estimate near 535 MiB. Its small timing gains need replication.
2. **Sparse work and tails.** F1 diagnostics logged 937 invocations per
   route including warmup. Of 611 nonempty continuations, median 58,
   p95 130.5, maximum 157. Only 35 exceeded 128. The first five additional
   attempts involved 35,502, 26,046, 15,013, 8,783 and 1,757 lanes in total.
   Full-suite active slots averaged just 51.5% F1 and 46.2% F4. In F4,
   38% of worker batches had at most 8,192 active games. Lane counts include
   the physical routing of any padded slots. They are separate from GPU utilization.
3. **Status headroom.** Of 922 nonempty status calls, median eligibility
   was 1,198, p95 6,957 and maximum 7,452. A fixed 6,144 would overflow
   88 times and 4,096 would overflow 325 times. Generic handler 15 covered
   80.7% of eligible lanes and 37.7% had nonzero boost metadata. This favors
   a small-batch path alongside 8,192 over blindly shrinking the single bucket.
4. **Recovery dominates packed 24.** The F4 profile cut D2D volume 19.7%.
   Two complete-suite overflows landed on one worker, costing 166.2 s of
   replay there. F1 split them between workers, costing 82.5 and 90.9 s.
   F4 steady had three replays. The current path starts a fresh eager CPU
   interpreter for each affected batch. Worker times overlap, so subtracting
   replay seconds from elapsed time would misstate a hypothetical speedup.
   Keep packed 32. Pending emission changed only Substitute and did not
   materially reduce total transfer volume.
5. **Scheduling.** F4 complete does no refill. In F4 steady, control
   refill averaged 6.45 s per worker, only 0.19 s between last submission
   and batch end. F1 complete had 6.54 s and 0.16 s respectively. Deferring
   that final fence addresses little of the cost. Compact F4 steady spent
   50.0 s per worker between step entry and readback submission, then 1.6 s
   in readback. Step time includes internal synchronization and GPU execution.
   Measure replacement chunk count, queue checks and host gaps separately.

## Memory and compilation

Main host RSS grew from 1.3 GiB after loading inputs to 6.4 GiB after
route extraction, 11.9 GiB after A7 and 18.1 GiB after compact status.
Timed windows reached 18.6 GiB. A profile replay reached 28.4 GiB sampled
RSS and the process high-water mark was 29.1 GiB. The isolated restart
peaked near 9.5 GiB. This pattern is consistent with retained compiler,
executable and profiling allocations. RSS does not resolve their exact owners.

Timed device memory peaked around 17.3 GiB out of 24 GiB. The main JAX
allocator reported 11.49 GiB peak live bytes and a 16 GiB pool at the
compact checkpoints. Compact status increased estimated temporary space
from 1,065 to 1,261 MiB despite moving less data. Stage temporary sizes
are not additive. Packed 24 did not reliably shrink the allocated pool.

| Group | Lowering | Backend compile/load | Total build including overhead | Group wall |
| --- | ---: | ---: | ---: | ---: |
| Main including probes | 702 s | 1,949 s | 2,687 s | 11,417 s |
| Packed 24 | 374 s | 943 s | 1,354 s | 3,209 s |
| Restart | 366 s | 30 s | 416 s | 1,360 s |

Main control stages plus A7 took 1,353 s, including 516 s for A7.
Additional builds cost 149 s pending, 525 s narrow hits, 153 s narrow
stat, 308 s compact status and 200 s for probes. Both initial groups
recorded 11 control cache misses and an A7 miss. Same-host restart recorded
11 control hits and an A7 hit. A7 backend time fell from 374 to 10 s,
while lowering still took 136 s. The logs establish reuse on restart.
They do not isolate why the imported 6E entries missed.

Of 267 minutes total, explicit build/load took 74.3 minutes (27.8%),
timed execution 72.8 (27.3%), other work inside the 36 trial windows
67.9 (25.4%), profiles 42.1 (15.8%) and diagnostic execution 5.3 (2.0%).
The remainder includes setup and orchestration. Each shard warms and
runs an eager scalar CPU reference before timing. Initialization, barriers,
validation and compression are also inside the non-timed window cost.
Time these individually before assigning the whole difference to CPU parity.

## Recommended next run

1. **6G.1 — confirmation.** Pair full-width status and compact 8,192
   in alternating order with at least three repeats at F4, plus F1 full
   evaluation. Check exact keys, observations, events and overflow branches
   on targeted fixtures. Confirm at the routine 65,536 width separately,
   testing 16,384 as a proportional starting point. Require repeatable
   ≥5% gains and no parity regression before changing defaults.
2. **6G.2 — A7 capacity.** Hold compact status fixed and compare 1,024
   against 256 first. Keep exact full-width fallback. Test 128 only if
   measured overflow penalties justify it. Retain hit order and PRNG draws.
   Measure fallback counts in F4 as well as F1. Skip 512 initially to save
   one expensive compile unless 256 overflows frequently.
3. **6G.3 — tail and state movement.** First test a single late
   consolidation of surviving F4 games into fewer workers at the same
   width. Preserve global game IDs, policies, counters and keys. Measure
   migration cost and worker imbalance. Separately attribute damage and
   finish copies by buffer shape, then prototype one smaller state update
   or a due-impact gate in finish. Preserve the existing delayed attack gate.
4. **6G.4 — benchmark cost.** Keep a single long-lived runner and reuse
   probes. Cache eager reference outputs by exact input, capacity and source
   fingerprint, still comparing every candidate output. Measure parity,
   warmup and archive time separately. Profile the matched control and
   finalists only. Retain full 98,304-game validation in every complete run.
   Skip the restart and packed-24 rebuild unless testing cache or recovery.
   Those two groups alone used 76 minutes here.

Local evidence lives under `.profiling/phase-six-f-results/`. The
`validated.json` file contains all timing windows. The extracted `data/`
tree contains per-worker markers and trace summaries. The `audit/` directory
contains the aggregation scripts and stage/graph breakdowns. Rerun the
scripts from the results directory after extracting the Perfetto captures.
