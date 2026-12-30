# ROCm GPU benchmark access

On the PyCharm host, the AMD Radeon RX 6650 XT is bound to `amdgpu`.
The default Codex shell can see the GPU in sysfs, but its device namespace
has neither `/dev/kfd` nor `/dev/dri`. In that shell, `rocminfo` exits with
“Unable to open /dev/kfd read-write”. Running the same probe in an approved
host command succeeds and enumerates the GPU.

## Restore access for a benchmark run

1. From the shell that will run the benchmark, check the device nodes and
   ROCm agent list.

   ```bash
   ls -l /dev/kfd /dev/dri/renderD*
   /opt/rocm/bin/rocminfo
   ```

2. In Codex, use a per-command sandbox escalation for the GPU probe and the
   benchmark. In `exec_command`, set `sandbox_permissions` to
   `require_escalated` and explain that the command needs the host ROCm
   device nodes. For a manual run, use a host terminal that can access
   those nodes. Run each GPU command in the same device-access context
   as the successful probe.
3. If the host probe also fails, inspect the host device nodes and their
   ownership. Missing nodes on the host need a host driver or device
   configuration check. If the nodes exist and access is denied, check
   `id` against the device ownership and ask the host administrator to grant
   access through the applicable device group or ACL. Repeat the probe
   from the intended runner.

## Verify JAX can execute on the GPU

From the Ninjax project root, use the project's virtual environment and the
ROCm plugin from the sibling `rayTracer` environment. This smoke test runs
each command-buffer configuration in a fresh process and checks the result
and its device placement at each width.

```bash
set -e
export NINJAX_ROCM_SITE="$PWD/../rayTracer/.venv/lib/python3.14/site-packages"
export HSA_OVERRIDE_GFX_VERSION=10.3.0 JAX_PLATFORMS=rocm,cpu
export JAX_ENABLE_COMPILATION_CACHE=false XLA_PYTHON_CLIENT_PREALLOCATE=false
for ninjax_mode in enabled disabled; do
  unset XLA_FLAGS
  if [ "$ninjax_mode" = disabled ]; then
    export XLA_FLAGS=--xla_gpu_enable_command_buffer=
  fi
  .venv/bin/python -B - "$ninjax_mode" <<'PY'
import os
import sys

sys.path.append(os.environ["NINJAX_ROCM_SITE"])
import jax
import jax.numpy as jnp

gpu = jax.devices("rocm")[0]
device_step = jax.jit(jax.vmap(lambda x: x * x + 1))
for width in (4, 8, 16):
    inputs = jax.device_put(jnp.arange(width), gpu)
    result = device_step(inputs).block_until_ready()
    assert result.devices() == {gpu}, result.devices()
    assert result.tolist() == [i * i + 1 for i in range(width)]
    print(f"{sys.argv[1]} width={width} device={gpu} model={gpu.device_kind} passed")
PY
done
```

All six smoke cases passed on `rocm:0` with the Radeon RX 6650 XT. The
smoke test verifies GPU access and execution. Use native trace graph launch
counts to verify command-buffer use in the staged battle workload.
[Staged GPU test matrix](experiments/staged-step-optimization-targets.md#gpu-test-matrix)

