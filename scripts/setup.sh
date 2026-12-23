#!/usr/bin/env bash
# Restore the shipped environment and verify local assets, entirely offline.
set -euo pipefail
OPD_SETUP_CODE_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd -P)"
if [[ "${1:-}" == "--help" || "${1:-}" == "-h" ]]; then
  cat <<'USAGE'
Usage: bash scripts/setup.sh [all|environment|assets|report|--check]

Copy MOPD-Bench/, models/, data/, conda-envs-pack/ as sibling directories.
all          Restore the offline environment, verify all asset hashes and check runtime inputs.
environment  Extract conda-envs-pack/mopd_eval.tar.gz and relocate it with conda-unpack.
assets       Verify data/manifest.json and models/manifest.json, including every SHA256.
report       Refresh local CPU environment and asset reports.
--check      Recheck the environment, asset hashes, graders and runtime data.

No downloads, pip/conda installs or GPU jobs are started. Startup scripts run 'all'
automatically when this copy has not been set up. Linux x86_64 and compatible
NVIDIA drivers/system libraries are required; the environment includes CUDA user libraries.
USAGE
  exit 0
fi
if [[ $# -gt 1 ]]; then
  echo "Expected at most one setup phase; use --help." >&2
  exit 2
fi
OPD_SETUP_PHASE="${1:-all}"
[[ "${OPD_SETUP_PHASE}" != "--check" ]] || OPD_SETUP_PHASE=check
case "${OPD_SETUP_PHASE}" in
  all|environment|assets|report|check)
    exec bash "${OPD_SETUP_CODE_ROOT}/bootstrap/start.sh" "${OPD_SETUP_PHASE}"
    ;;
  *) echo "Unknown setup phase: ${OPD_SETUP_PHASE}; use --help." >&2; exit 2 ;;
esac
