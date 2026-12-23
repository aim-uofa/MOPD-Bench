#!/usr/bin/env bash
# Explicit online acquisition of public datasets and official pretrained models.
set -euo pipefail
OPD_PREPARE_CODE="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd -P)"
OPD_PREPARE_ROOT="${AGENTIC_OPD_ROOT:-$(dirname -- "${OPD_PREPARE_CODE}")}"
if [[ -z "${OPD_PREPARE_PYTHON:-}" ]]; then
  for _cand in \
    "${AGENTIC_OPD_ENV:-}/bin/python" \
    "${OPD_PREPARE_ROOT}/conda-envs/mopd_eval/bin/python" \
    "/tmp/mopd-tpu-venv/bin/python" \
    "$(command -v python3 || true)"; do
    if [[ -n "${_cand}" && -x "${_cand}" ]]; then
      OPD_PREPARE_PYTHON="${_cand}"
      break
    fi
  done
fi
if [[ -z "${OPD_PREPARE_PYTHON:-}" || ! -x "${OPD_PREPARE_PYTHON}" ]]; then
  echo "Missing Python environment. Run bash scripts/setup_env_gpu.sh (GPU) or bash scripts/setup_env_tpu.sh (TPU) first." >&2
  exit 1
fi
if [[ -z "${AGENTIC_OPD_ENV:-}" ]]; then
  _opd_cand_env="$(cd -- "$(dirname -- "${OPD_PREPARE_PYTHON}")/.." && pwd -P)"
  if [[ -f "${_opd_cand_env}/lib/server/libjvm.so" || -f "${_opd_cand_env}/lib/jvm/lib/server/libjvm.so" ]]; then
    export AGENTIC_OPD_ENV="${_opd_cand_env}"
  fi
fi
export PYTHONPATH="${OPD_PREPARE_CODE}"
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
exec "${OPD_PREPARE_PYTHON}" "${OPD_PREPARE_CODE}/scripts/prepare_assets.py" "$@"
