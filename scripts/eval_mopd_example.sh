#!/usr/bin/env bash
set -euo pipefail
OPD_CODE_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd -P)"
OPD_PROJECT_ROOT="${AGENTIC_OPD_ROOT:-$(dirname -- "${OPD_CODE_ROOT}")}"
# Note: For standard one-click GPU/TPU evaluation, prefer scripts/eval_gpu.sh or scripts/eval_tpu.sh.
# Evaluation defaults: temperature=0.4 for every benchmark; output token caps:
# All single-turn benchmarks=16384; agents=512 per interaction.
# Optional overrides: --temperature, --response-length (single-turn), --agent-response-length.
# AIME24/AIME25/HMMT25 pool the requested seeds for generation, then grade/save each seed.
# The blocks below request 8 seeds for these three, 1 for others; CLI default is 1.
# SearchQA default global batch size = 32 x GPU count; --batch-size overrides the global size.
bash "${OPD_CODE_ROOT}/scripts/mopd.sh" eval \
  --num-seeds 1 \
  --model "${OPD_PROJECT_ROOT}/models/pretrained_models/Qwen3.5-2B" \
  --benchmarks gsm8k,math500,humaneval_plus,mbpp_plus,livecodebench_v5,livecodebench_v6,ifeval,ifbench,alfworld,webshop,searchqa \
  --run_name eval_pretrained_qwen3.5-2b_six_domains_1 \
  "$@"

bash "${OPD_CODE_ROOT}/scripts/mopd.sh" eval \
  --num-seeds 8 \
  --model "${OPD_PROJECT_ROOT}/models/pretrained_models/Qwen3.5-2B" \
  --benchmarks aime24,aime25,hmmt25 \
  --run_name eval_pretrained_qwen3.5-2b_six_domains_2 \
  "$@"

# Optional standalone SearchQA rerun:
# bash "${OPD_CODE_ROOT}/scripts/mopd.sh" eval \
#   --num-seeds 1 \
#   --model "${OPD_PROJECT_ROOT}/models/pretrained_models/Qwen3.5-2B" \
#   --benchmarks searchqa \
#   --run_name eval_pretrained_qwen3.5-2b_six_domains_searchqa \
#   "$@"

# Teacher evaluations run sequentially after the pretrained model.
# Forward shared options first so each teacher keeps its own model, domain and run name.
# Math teacher
bash "${OPD_CODE_ROOT}/scripts/mopd.sh" eval \
  --num-seeds 1 \
  "$@" \
  --model "${OPD_PROJECT_ROOT}/models/teacher_models/Qwen3.5-2B-GRPO-math" \
  --benchmarks gsm8k,math500 \
  --run_name eval_teacher_qwen3.5-2b_math_1

bash "${OPD_CODE_ROOT}/scripts/mopd.sh" eval \
  --num-seeds 8 \
  "$@" \
  --model "${OPD_PROJECT_ROOT}/models/teacher_models/Qwen3.5-2B-GRPO-math" \
  --benchmarks aime24,aime25,hmmt25 \
  --run_name eval_teacher_qwen3.5-2b_math_2

# Code teacher
bash "${OPD_CODE_ROOT}/scripts/mopd.sh" eval \
  --num-seeds 1 \
  "$@" \
  --model "${OPD_PROJECT_ROOT}/models/teacher_models/Qwen3.5-2B-GRPO-code" \
  --benchmarks humaneval_plus,mbpp_plus,livecodebench_v5,livecodebench_v6 \
  --run_name eval_teacher_qwen3.5-2b_code

# Instruction-following teacher
bash "${OPD_CODE_ROOT}/scripts/mopd.sh" eval \
  --num-seeds 1 \
  "$@" \
  --model "${OPD_PROJECT_ROOT}/models/teacher_models/Qwen3.5-2B-GRPO-instruction_following" \
  --benchmarks ifeval,ifbench \
  --run_name eval_teacher_qwen3.5-2b_instruction_following

# ALFWorld teacher
bash "${OPD_CODE_ROOT}/scripts/mopd.sh" eval \
  --num-seeds 1 \
  "$@" \
  --model "${OPD_PROJECT_ROOT}/models/teacher_models/Qwen3.5-2B-GRPO-ALFWorld" \
  --benchmarks alfworld \
  --run_name eval_teacher_qwen3.5-2b_alfworld

# WebShop teacher
bash "${OPD_CODE_ROOT}/scripts/mopd.sh" eval \
  --num-seeds 1 \
  "$@" \
  --model "${OPD_PROJECT_ROOT}/models/teacher_models/Qwen3.5-2B-GRPO-WebShop" \
  --benchmarks webshop \
  --run_name eval_teacher_qwen3.5-2b_webshop

# SearchQA teacher
bash "${OPD_CODE_ROOT}/scripts/mopd.sh" eval \
  --num-seeds 1 \
  "$@" \
  --model "${OPD_PROJECT_ROOT}/models/teacher_models/Qwen3.5-2B-GRPO-SearchQA" \
  --benchmarks searchqa \
  --run_name eval_teacher_qwen3.5-2b_searchqa
