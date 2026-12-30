#!/usr/bin/env bash
# Reuse Phase 6E GPU preflight, monitoring, and shutdown-safe cleanup.
set -euo pipefail
export NINJAX_PHASE6E_PYTHON=${NINJAX_PHASE6G_PYTHON:-python}
exec bash "$(dirname "$0")/run_phase_six_e.sh" --phase-six-g "$@"
