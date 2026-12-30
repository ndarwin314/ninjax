#!/usr/bin/env bash
# Reuse the verified GPU preflight, monitoring and cleanup from Phase 6E.
set -euo pipefail
export NINJAX_PHASE6E_PYTHON=${NINJAX_PHASE6F_PYTHON:-python}
exec bash "$(dirname "$0")/run_phase_six_e.sh" --phase-six-f "$@"
