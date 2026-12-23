#!/usr/bin/env bash
# paths.sh must already have selected the sibling project directories.
if [[ -f "${AGENTIC_OPD_ROOT}/conda-envs-pack/manifest.json" ]]; then
  if ! python -B -S "${AGENTIC_OPD_CODE_ROOT}/bootstrap/ready.py"; then
    bash "${AGENTIC_OPD_CODE_ROOT}/scripts/setup.sh" all
  fi
elif [[ ! -x "${AGENTIC_OPD_ENV}/bin/python" ]]; then
  echo "Missing GPU Python environment at ${AGENTIC_OPD_ENV}." >&2
  echo "Build it first with: bash ${AGENTIC_OPD_CODE_ROOT}/scripts/setup_env_gpu.sh" >&2
  exit 1
fi
