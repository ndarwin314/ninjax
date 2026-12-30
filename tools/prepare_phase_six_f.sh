#!/usr/bin/env bash
# Verify the seed cache before creating the immutable transfer manifest.
set -euo pipefail
root=$(cd "$(dirname "$0")/.." && pwd)
(cd "$root/.profiling/phase-six-e-results"; grep '  phase6e-cache.tar$' phase6e.sha256 | sha256sum -c -)
exec bash "$root/tools/prepare_phase_six_e.sh" --phase-six-f "$@"
