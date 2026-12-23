#!/usr/bin/env bash
set -euo pipefail
# Set before Python/PyArrow starts; preserve explicit allocator configuration.
if [[ "${1:-}" == "eval" || "${1:-}" == "eval-batch" ]]; then
    export JE_ARROW_MALLOC_CONF="${JE_ARROW_MALLOC_CONF:-background_thread:false}"
fi
OPD_CODE_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd -P)"
source "${OPD_CODE_ROOT}/bootstrap/paths.sh"
source "${OPD_CODE_ROOT}/bootstrap/ensure.sh"
# Preserve an explicitly empty device list; the launcher reports it instead of
# unexpectedly selecting GPU 0. Unset variables retain the single-GPU default.
export CUDA_VISIBLE_DEVICES="${GPU_ID-${CUDA_VISIBLE_DEVICES-0}}"
cd "${OPD_CODE_ROOT}"
exec "${AGENTIC_OPD_ENV}/bin/python" -B -m opd.launch "$@"
