#!/usr/bin/env bash
set -euo pipefail
SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)"
source "${SCRIPT_DIR}/paths.sh"
BOOTSTRAP_LOG="${AGENTIC_OPD_ROOT}/logs/bootstrap/bootstrap_$(date -u +%Y%m%dT%H%M%SZ).log"
mkdir -p -- "$(dirname -- "${BOOTSTRAP_LOG}")"
echo "${BOOTSTRAP_LOG}" > "${SCRIPT_DIR}/bootstrap.logpath"
echo "Bootstrap runs in the foreground; bootstrap.py records its PID in bootstrap/bootstrap.pid."
echo "Log: ${BOOTSTRAP_LOG}"
bash "${SCRIPT_DIR}/run.sh" "$@" 2>&1 | tee "${BOOTSTRAP_LOG}"
