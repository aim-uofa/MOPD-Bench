#!/usr/bin/env bash
set -euo pipefail
OPD_CODE_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd -P)"
OPD_PROJECT_ROOT="${AGENTIC_OPD_ROOT:-$(dirname -- "${OPD_CODE_ROOT}")}"
# Optional: append --val-every (every 10 steps) or --val-every 20.
# Without this flag validation is disabled. Default: trained domains, 1 seed
# each; aime24/aime25/hmmt25 use 8 seeds. --val-benchmarks selects a subset.
# Training output caps: code=16384, math/instruction_following=4096, agents=512.
# Validation follows eval defaults: all single-turn benchmarks=16384; agents=512.
bash "${OPD_CODE_ROOT}/scripts/mopd.sh" train \
  --method vanilla_opd_sampled_token \
  --student "${OPD_PROJECT_ROOT}/models/pretrained_models/Qwen3.5-2B" \
  --domains math,code,instruction_following,alfworld,webshop,searchqa \
  --teacher "math=${OPD_PROJECT_ROOT}/models/teacher_models/Qwen3.5-2B-GRPO-math" \
  --teacher "code=${OPD_PROJECT_ROOT}/models/teacher_models/Qwen3.5-2B-GRPO-code" \
  --teacher "instruction_following=${OPD_PROJECT_ROOT}/models/teacher_models/Qwen3.5-2B-GRPO-instruction_following" \
  --teacher "alfworld=${OPD_PROJECT_ROOT}/models/teacher_models/Qwen3.5-2B-GRPO-ALFWorld" \
  --teacher "webshop=${OPD_PROJECT_ROOT}/models/teacher_models/Qwen3.5-2B-GRPO-WebShop" \
  --teacher "searchqa=${OPD_PROJECT_ROOT}/models/teacher_models/Qwen3.5-2B-GRPO-SearchQA" \
  --run_name mopd_qwen3.5-2b_six_domains \
  --val-every 10 \
  --save-every 20 --keep-checkpoints 3 \
  "$@"
