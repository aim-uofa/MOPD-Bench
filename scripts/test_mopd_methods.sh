#!/usr/bin/env bash
set -euo pipefail
OPD_CODE_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd -P)"
source "${OPD_CODE_ROOT}/bootstrap/paths.sh"
# Default smoke suite covers all 10 registered OPD / native-MOPD methods (7 steps each).
methods=(
  vanilla_opd_sampled_token
  vanilla_opd_student_topk
  vanilla_opd_teacher_topk
  exopd
  eopd
  aopd
  vopd
  latent_mopd
  mopd_router
  trust_mopd
)
printf -v methods_csv '%s,' "${methods[@]}"
# The supervisor is stdlib-only. Each actual run uses mopd.sh's normal setup.
exec python -B "${OPD_CODE_ROOT}/opd/training/smoke_methods.py" --methods "${methods_csv%,}" "$@"
