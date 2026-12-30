#!/usr/bin/env bash
# Package current sources and the verified Phase 6F cache for Phase 6G.
set -euo pipefail
root=$(cd "$(dirname "$0")/.." && pwd)
(( $# <= 1 )) || { echo "Usage: $0 [TRANSFER_DIR]" >&2; exit 2; }
transfer=${1:-"$root/.profiling/phase-six-g-prep/transfer"}
exec bash "$root/tools/prepare_phase_six_e.sh" --current "$transfer"
