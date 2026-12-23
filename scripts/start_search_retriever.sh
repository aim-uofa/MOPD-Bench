#!/usr/bin/env bash
set -euo pipefail
OPD_CODE_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd -P)"
source "${OPD_CODE_ROOT}/bootstrap/paths.sh"
source "${OPD_CODE_ROOT}/bootstrap/ensure.sh"
export CUDA_VISIBLE_DEVICES="${GPU_ID-${CUDA_VISIBLE_DEVICES-0}}"
cd "${OPD_CODE_ROOT}"
exec "${AGENTIC_OPD_ENV}/bin/python" -B -m opd.benchmarks.retrieval serve --project-root "${AGENTIC_OPD_ROOT}" --port 18081 "$@"
