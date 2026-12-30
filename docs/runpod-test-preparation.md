# Preparing Ninjax tests for Runpod

Start on the local machine, from the repository root. Finish packaging and
checking the test inputs before renting a GPU. The commands below use the
[Phase 6A damage screen](experiments/phase-six-a.md) as a worked example. For later phases,
change the runner, case list, output paths and focused tests together.

The [Phase 6G Runpod batch](experiments/phase-six-g.md#runpod-batch) covers the event rewrite, full-suite confirmation and stage reuse.

## Current catalogue workflow

For the earlier catalogue comparison, see the
[archived reproduction settings](experiments/gpu-baselines.md#reproduction-settings-and-evidence).
The historical damage screen below does not run the catalogue comparison.
Keep the original 6C capture, the latest verified cache and a freshly built
source overlay separate. The original catalogue source archive needed a
runner fix for the output leaf count. Verify the current runner uses the
compiled output tree before packaging.

Use the connected Runpod tools for availability, pricing, pod creation and
shutdown verification. Use direct SSH for shell access and file transfer.
The local identity is `~/.ssh/runpod`. Keep it local. Obtain the current
mapped SSH port from the pod and verify the host key before connecting.

```bash
ssh -i ~/.ssh/runpod -o IdentitiesOnly=yes -p "$port" "root@$host" 'nvidia-smi -L && df -h /workspace'
scp -i ~/.ssh/runpod -o IdentitiesOnly=yes -P "$port" transfer.sha256 "root@$host:/workspace/incoming/"
```

Create the incoming directory first and transfer all files named in the
manifest. The last run used a Python 3.14 base and selected site-packages
from the Docker archive. Inspect the saved launch script and verify the
base and layer layout before reusing that procedure. The layer indices
are specific to that image. Keep the source overlay first on the import
path and check the effective module locations.

## Operating defaults after Phase 6A

For routine GPU validation, use the shared move catalogue, A7-1024,
width 65,536 and the full 98,304-game reference through final drain.
Use status lane compaction at capacity 16,384, packed 32 events with
overflow recovery and R0 routing. Gather eligible status lanes in order,
drop padded writes and execute the full route above capacity. The 8,192
bucket at width 32,768 was measured in [6F](experiments/phase-six-f-results.md).
The proportional bucket at 65,536 awaits GPU confirmation. Use the
current [launcher](../tools/run_phase_six_d.sh) and current prepared
sources together. Rebuild archived packages before using this default.

```bash
bash tools/run_phase_six_d.sh "$workspace" "$results"
bash tools/run_phase_six_d.sh "$workspace" "$results" --execute
```

The first command previews the manifest. Check `options.status_capacity`
and the compiled report's `status_capacity`. The default runs one complete
A7 rollout. Explicit historical batches retain their comparison settings.
The low-level `tools.phase_six_a` CLI accepts `--status-capacity 0` for
a full-width status control.

### Current package and confirmation

Rebuild after source edits with the project virtual environment active.

```bash
bash tools/prepare_phase_six_e.sh --current "$PWD/.profiling/status-prep/transfer"
```

This verifies the 6F cache SHA-256 before packaging. Transfer the contents
with symlinks dereferenced. On the pod, use a fresh workspace and the
verified Python 3.14 runtime. For runtime extraction set
`NINJAX_EXTRACT_SITE_PACKAGES=1` when invoking the generated unpack script.
Use the verified image directly or add the extracted site-packages to
PYTHONPATH as in the [6F procedure](experiments/phase-six-f.md#prepare-and-launch).

For a change to the status path, run one of these matched plans in a fresh
results directory. Append `--execute` after checking the preview.

```bash
bash tools/run_phase_six_f.sh "$workspace" "$results" status-check
bash tools/run_phase_six_f.sh "$workspace" "$results" status-check-f4
bash tools/run_phase_six_f.sh "$workspace" "$results" status-profile
```

- `status-check` runs three alternating pairs of full-width and compact
  status at 65,536. The six complete trials use the original reference.
- `status-check-f4` repeats the comparison at 3 × 32,768 with an 8,192
  bucket. Each trial also runs a separate 40-batch sustained window.
- `status-profile` replaces the default-width check when traces are needed.
  It adds just two captures after timing, one per final-pair variant.
  The historical `all` plan still reproduces the original 6F matrix.

All three plans keep a single process, packed 32 and one compiled schedule
with a replaceable status stage. Reset state, random inputs and counters
between trials. Compare each pair and report the median gain and spread.
Require parity and repeatable improvement of at least 5% to claim a speedup.
Check exact-capacity, padded and forced-overflow cases locally as well.

### Separate overhead from useful work

The first-lane CPU reference cache is process-local and bounded to 16
entries and 64 MiB of array data. The key includes scalar input values and
tree metadata, PRNG representation, event settings, source fingerprint
and runtime configuration. A hit skips only the eager reference calculation.
Compare every candidate output and validate every complete trajectory.
Inspect `parity_cache` in session reports and per-window deltas for paired
runs. Each shard records `overhead_seconds` covering initialization, runner
setup, warmup, parity, synchronization and trace work. Inspect trajectory
validation separately. Some host intervals overlap GPU execution or other
workers. Use elapsed wall time across workers for throughput.

Keep the same writable persistent cache across compatible jobs. Check
per-stage cache events and compare StableHLO fingerprints alongside source,
JAX, CUDA, flags and shape metadata. Fingerprints are diagnostic evidence,
not JAX cache keys. Set `JAX_EXPLAIN_CACHE_MISSES=true` on a diagnostic run
to retain miss explanations and helper fingerprints. Avoid fresh processes,
packed-24 rebuilds and full trace matrices in routine testing.

Phase 6A produced 24.5 GB of results, including 36 profiler captures. Its
damage screen reused compiled stages across candidates, but seven separate
secondary runs each spent about seven to eight minutes lowering and building
executables. The following practices address both costs.

### Reuse compilation across cases and pods

- Group compatible cases in one process. Pass repeated `--snapshot` options
  and `--width 4096` to the [shared secondary runner](experiments/phase-six-a.md#phase-6a2-launch).
  It checks valid outputs against unpadded S0 chunks. Keep the 24,576-lane
  synthetic panel as a separate shape.
- Restore a trusted cache before starting JAX. Use the same writable
  `/workspace/cache/jax` directory for screening, profiling and validation.
  Record the image digest, JAX and jaxlib versions, CUDA stack, GPU model,
  XLA flags, shapes and dtypes alongside the cache. Let JAX check each entry
  for compatibility. Record stage build or load times and observed cache
  hits and misses. A cache-enabled flag alone does not establish reuse.
- While the pod is available, check whether the cache needs an export.
  After the last writer exits, archive and verify it separately from results
  if it lives on ephemeral storage. Reuse an existing authorized persistent
  mount when available. Include its ongoing storage cost in the run report.
  Keep compiled files out of the Docker image and source overlay.

### Limit profiling and transfer overhead

- Screen all variants with warmed timings and parity first. For routine
  profiling, select the control and strongest candidate on a representative
  full batch. Add an opening or drain capture when it answers a specific
  question. Honor requests for complete traces. Use `--profile-batch` and
  repeated `--profile-label` options with `--profile` to limit traces within
  the same screen. Verify the selections in the dry-run manifest.
- Save full snapshots when needed for replay. Retain the smaller secondary
  operands for secondary testing. Record which inputs and traces were
  requested, generated and transferred. Keep all requested raw artifacts.
- Before rental, estimate upload, execution, verification and download time.
  Include time spent transferring files while the pod is billed. Estimate
  remaining transfer time from the change in bytes over a measured interval.
  For example, 24.5 GB at 10 MB/s takes about 41 minutes before verification.
  Check local free space and transfer tooling on both ends. Prefer resumable
  transfer for large captures when available.

## 1. Define the comparison

- Record the question, control, candidates, width, seed, sample count and
  correctness checks. Use one run per configuration with multiple warmed
  samples. Use the same captured inputs for each compatible candidate.
- Follow the [project test defaults](../AGENTS.md#tests-and-compilation).
  Use the faster CPU testing settings locally, preserve CUDA flags, and enable
  the persistent JAX cache. Reuse a shared runner and unchanged compiled
  stages. Reset state, random streams and counters between cases.
- Measure accepted decisions/s including replacement, synchronization and
  overflow recovery for continuous runs. Report snapshot timings separately.
  Keep profiler captures outside the throughput window.
- Decide which cases run immediately and which depend on screening results.
  Phase 6A screens damage first, uses captured inputs for secondary effects,
  then validates finalists against A0. See the [optimization plan](optimization-plans.md).

## 2. Check the checkout and generate a dry run

Use Bash and the project virtual environment. Keep the local 8 GB test budget
across concurrent jobs. The Runpod build can use the available host RAM.
GPU memory limits are independent of this host setting.

```bash
set -euo pipefail
prep=$(mktemp -d "$PWD/.profiling/runpod-prep-XXXXXX")
echo "$prep"
git rev-parse HEAD > "$prep/revision.txt"
git status --short > "$prep/worktree.txt"
export JAX_ENABLE_COMPILATION_CACHE=true
export JAX_COMPILATION_CACHE_DIR="$PWD/.profiling/jax-cache"
.venv/bin/python -m pytest -q unit_tests/benchmarks/test_phase_six_a.py \
  2>&1 | tee "$prep/tests.log"
.venv/bin/python -m tools.phase_six_a --output /workspace/results/phase-six-a \
  --bank /workspace/bank --reference /workspace/reference \
  --cache /workspace/cache/jax --diagnostics --save-snapshots \
  --secondary-inputs 4096 > "$prep/plan.json"
```

Omitting `--execute` prints the plan. Check the selected backend, full width
24,576, compact capacities 256/1,024/4,096, captures 0/80/250, control A0,
candidate labels, output and cache paths. Add `--profile` for a separate
diagnostic capture when requested. Run the affected mechanic and batched
tests as appropriate. Keep test logs with the plan.

## 3. Assemble the inputs

| Local artifact | Purpose on the pod |
| --- | --- |
| `.profiling/phase-six-a/image/ninjax-phase6a.tar` | Prepared Linux AMD64 Docker image with CUDA dependencies, engine, tools and tests |
| `.profiling/event-study/launch/event-bank.tar.gz` | Extract under `/workspace` to create `bank/` |
| `.profiling/phase-four/reference.tar.gz` | Extract under `/workspace` to create `reference/` |
| `ninjax-pod-context.tar.gz` in the preparation directory | Current source for an earlier compatible image, or a local record of the exact checkout used |

Compare the archived manifests directly. The reference covers games 0–98,303
from the larger team bank. Use the trusted project archives because they
contain serialized Python objects.

```bash
bank=.profiling/event-study/launch/event-bank.tar.gz
ref=.profiling/phase-four/reference.tar.gz
image=.profiling/phase-six-a/image/ninjax-phase6a.tar
tar -xOf "$bank" bank/manifest.json > "$prep/bank.json"
tar -xOf "$ref" reference/bank.json > "$prep/reference-bank.json"
cmp "$prep/bank.json" "$prep/reference-bank.json"
tar -tzf "$ref" | sort
```

Check for all six cohort files and the control reference. If the bank differs,
resolve the input mismatch before running. The historical reference contains
5,742,940 accepted decisions. Snapshot parity additionally checks full output
leaves, including PRNG keys and event ordering.

### Choose the image and source

Reuse a trusted image when its Python, JAX, CUDA and dependency versions match.
For dependency changes, rebuild from the current [Dockerfile](../Dockerfile)
using the repository's [.dockerignore](../.dockerignore). Save a distinct
archive for the new build.

```bash
docker build --platform linux/amd64 -t ninjax-cuda-test:phase6a .
image="$prep/ninjax-phase6a.tar"
docker save -o "$image" ninjax-cuda-test:phase6a
docker run --rm -e JAX_PLATFORMS=cpu ninjax-cuda-test:phase6a \
  python -m pytest --collect-only -q unit_tests/benchmarks/test_phase_six_a.py
```

For code-only changes, package the reviewed working tree, including new
untracked source files. Review the file list before creating the archive.
Exclude credentials, private keys, virtual environments, compiler caches,
compiled objects and prior results. Keep the bank and reference separate.

```bash
git ls-files -co --exclude-standard -- ninjax tools unit_tests docs/mechanics \
  docs/experiments/phase-six-a.md main.py pytest.ini Dockerfile .dockerignore \
  requirements.txt requirements-cuda.txt |
  while IFS= read -r path; do
    if [ -f "$path" ]; then printf '%s\n' "$path"; fi
  done | LC_ALL=C sort -u > "$prep/source-files.txt"
less "$prep/source-files.txt"
tar -czf "$prep/ninjax-pod-context.tar.gz" -T "$prep/source-files.txt"
tar -dzf "$prep/ninjax-pod-context.tar.gz"
sha256sum "$image" "$bank" "$ref" "$prep/ninjax-pod-context.tar.gz" \
  > "$prep/checksums.sha256"
sha256sum -c "$prep/checksums.sha256"
awk '{sub(/^.*\//, "", $2); print $1 "  " $2}' "$prep/checksums.sha256" \
  > "$prep/transfer.sha256"
```

Regenerate checksums after any edit or rebuild. Keep local provenance files
with the run. If the pod pulls the image directly, record its immutable
registry digest and omit the image tar entry from the transfer manifest.

## 4. Report readiness and deploy when requested

Report the planned cases, local checks, remaining GPU-only checks, artifact
locations, estimated disk needs and expected runtime. For a preparation-only
request, stop here. For deployment, check live RTX 4090 availability, hourly
price and CUDA 13 driver compatibility. If the 4090 is unavailable, report
available alternatives and ask which to use. Follow the current Runpod
provisioning instructions and the user's authorization for billing and uploads.

- **Private registry.** Use the digest and read-only credential as described
  in the [Phase 6A launch procedure](experiments/phase-six-a.md#launch-on-a-future-runpod).
  The image starts in `/opt/ninjax`. Arrange a working file transfer path
  before launch. The image's default sleep command provides no SSH server.
- **Direct transfer.** Earlier runs used a matching Python base pod with
  direct SSH and transferred the saved image and archives. This requires
  a verified way to use the image layers on the host. A Docker archive
  needs an image loader or a compatible layer extraction procedure. Extracting
  the outer tar alone only exposes the image manifest and blobs. Check the
  bootstrap method before choosing this route.

Use the registered SSH public key for SSH-enabled pods. Keep the private
key on the local machine. Verify the mapped host and port, host key, GPU,
free disk space and writable cache before launching. Allow space for the
unpacked inputs, snapshots, traces, cache and downloaded results.

## 5. Verify the pod and start the run

Stage the transferred files together in `/workspace/incoming`. In the
configured CUDA image environment, verify the transfer and extract inputs
into a fresh workspace. For a source overlay use a clean directory so files
deleted since the image build cannot shadow the current checkout.

```bash
set -euo pipefail
cd /workspace/incoming
sha256sum -c transfer.sha256
tar -xzf event-bank.tar.gz -C /workspace
tar -xzf reference.tar.gz -C /workspace
cmp /workspace/bank/manifest.json /workspace/reference/bank.json
src=$(mktemp -d /workspace/ninjax-src-XXXXXX)
tar -xzf ninjax-pod-context.tar.gz -C "$src"
cd "$src"
mkdir -p /workspace/cache/jax /workspace/results
export JAX_ENABLE_COMPILATION_CACHE=true
export JAX_COMPILATION_CACHE_DIR=/workspace/cache/jax
export JAX_PLATFORMS=cuda,cpu
nvidia-smi -L
df -h /workspace
python -c 'import jax; print(jax.__version__, jax.devices()); assert jax.default_backend() == "gpu"'
run=$(mktemp -d /workspace/results/phase-six-a-XXXXXX)
echo "$run"
export run
nohup bash -c '
  python -u -m tools.phase_six_a --bank /workspace/bank \
    --reference /workspace/reference --cache "$JAX_COMPILATION_CACHE_DIR" \
    --output "$run/screen" --diagnostics --save-snapshots \
    --secondary-inputs 4096 --execute
  status=$?
  echo "$status" > "$run/exit-status"
  exit "$status"
' > "$run/run.log" 2>&1 < /dev/null &
echo "$!" > "$run/pid"
```

Record the pod ID, image digest, run directory and PID locally. Check that
the effective manifest matches the dry run apart from execution and run
paths. A writable cache survives pod replacement only if its storage is
retained or the trusted cache is copied back. Keep caches outside the image.

## 6. Monitor, retrieve and close out

Monitor through shutdown. Schedule the next approved stage as soon as its
inputs pass verification. The example above launches the damage screen only.
Track secondary replay, synthetic checks and any requested finalist validation
separately. If selection requires later analysis, retrieve the outputs and
stop the pod promptly instead of leaving it idle awaiting a decision.

During normal compilation, check approximately every 5–10 minutes rather
than polling each stage. Check sooner when a failure, completion, balance
limit or another time-sensitive condition is expected. Read compact status
information such as the active case, process state, completed cases, latest
error and remaining balance. Keep full logs on disk for later analysis.
Avoid repeating unchanged log excerpts in tool output.

Do not send routine progress summaries during a run unless the user asks.
Notify the user if a decision is needed or a significant failure or cost
concern changes the plan. Continue monitoring, retrieving results and verifying
shutdown without waiting for a status request. Provide the completed results
and shutdown status at the end.

Copy completed, immutable files while later cases run when transfer activity
will not affect measurements. Prioritize reports and logs, then snapshots
and traces. For large checksum jobs, use a detached process with an exit
status file outside the results tree. Wait for the manifest to finish before
copying it. Reconcile any early downloads against that final manifest.

1. Check the process, log, per-case outputs, GPU activity and disk usage.
   Compilation can leave the GPU idle. Confirm progress in stage reports.
   A missing exit-status file requires checking the process and logs.
2. Verify exit status, expected cases, parity, fallback counts and requested
   trace files. Preserve failures. Resume missing cases in a fresh directory
   and record any source or configuration changes.
3. After all writers finish, generate a relative checksum list on the pod.
   Copy the run directory and list back using the configured file transfer
   path. Verify locally before stopping the pod.

   ```bash
   # On the pod, from the completed run directory
   cd "$run"
   find . -type f ! -name results.sha256 -print0 | sort -z | \
     xargs -0 -r sha256sum > results.sha256
   # Locally, from the downloaded copy of that directory
   sha256sum -c results.sha256
   ```

4. Retain the manifest, logs, comparisons, raw timings, parity reports,
   compilation and memory records, snapshots and profiler traces under
   `.profiling/<phase>/results/`. Verify the cache export if applicable.
   Stop the test pod immediately after verification and confirm `EXITED`
   through Runpod. Record any retained billable storage.
5. Report completed and failed cases, accepted decisions/s, latency,
   utilization, peak memory, setup and total wall time, cache use, local
   artifact paths and shutdown status. Flag missing telemetry explicitly.
