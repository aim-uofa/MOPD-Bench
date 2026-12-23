#!/usr/bin/env bash
set -euo pipefail
SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)"
source "${SCRIPT_DIR}/paths.sh"
exec 9>"${SCRIPT_DIR}/bootstrap.lock"
# Concurrent launches wait for setup, then verify/reuse the completed prefix.
flock 9
exec python -B -S "${SCRIPT_DIR}/bootstrap.py" "$@"
