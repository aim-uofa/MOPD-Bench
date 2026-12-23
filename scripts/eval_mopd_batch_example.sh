#!/usr/bin/env bash
set -euo pipefail
OPD_CODE_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd -P)"
OPD_PROJECT_ROOT="${AGENTIC_OPD_ROOT:-$(dirname -- "${OPD_CODE_ROOT}")}"
# One Ray job: pretrained creates the pools; the two teachers reuse them.
# Each --job supplies a complete model path, benchmarks, and a unique run name.
bash "${OPD_CODE_ROOT}/scripts/mopd.sh" eval-batch \
  --num-seeds 1 \
  --run-name eval_2b_agent_batch \
  --job "${OPD_PROJECT_ROOT}/models/pretrained_models/Qwen3.5-2B" \
    alfworld,webshop eval_batch_pretrained_qwen3.5-2b_agents \
  --job "${OPD_PROJECT_ROOT}/models/teacher_models/Qwen3.5-2B-GRPO-ALFWorld" \
    alfworld eval_batch_teacher_qwen3.5-2b_alfworld \
  --job "${OPD_PROJECT_ROOT}/models/teacher_models/Qwen3.5-2B-GRPO-WebShop" \
    webshop eval_batch_teacher_qwen3.5-2b_webshop \
  "$@"
