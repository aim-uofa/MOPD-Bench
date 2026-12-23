#!/usr/bin/env bash
# Graders and their dependencies are included in the offline environment pack.
set -euo pipefail
if [[ $# -gt 1 || ( $# == 1 && "${1}" != "--check" ) ]]; then
  echo "Usage: bash scripts/setup_mopd_eval.sh [--check]" >&2
  exit 2
fi
OPD_CODE_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd -P)"
source "${OPD_CODE_ROOT}/bootstrap/paths.sh"
source "${OPD_CODE_ROOT}/bootstrap/ensure.sh"
exec "${AGENTIC_OPD_ENV}/bin/python" -B "${OPD_CODE_ROOT}/scripts/check_runtime_assets.py"
