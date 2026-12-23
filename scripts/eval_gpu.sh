#!/usr/bin/env bash
# One-click GPU evaluation launcher for trained checkpoints, official pretrained base models,
# and released domain GRPO teacher models.
# Default evaluation setting:
#   - Competition math (aime24, aime25, hmmt25): 32 seeds (mean & sample std)
#   - All other selected benchmarks: 4 seeds (mean & sample std)
#   - Benchmarks selectable via --benchmarks (default: all 14 benchmarks)
# Symmetric CLI with scripts/eval_tpu.sh.
#
# Examples:
#   # 1) Evaluate a trained checkpoint across 8 GPUs:
#   GPU_ID=0,1,2,3,4,5,6,7 bash scripts/eval_gpu.sh \
#     --model /path/to/checkpoints/mopd_gpu_2b_vanilla/global_step_300 \
#     --benchmarks all \
#     --run-name eval_2b_vanilla_step300
#
#   # 2) Evaluate an official pretrained base model:
#   GPU_ID=0,1,2,3,4,5,6,7 bash scripts/eval_gpu.sh \
#     --pretrained --size 2b --benchmarks all
#
#   # 3) Evaluate a single domain teacher (or '--teacher all' for all 6 teachers):
#   GPU_ID=0,1,2,3,4,5,6,7 bash scripts/eval_gpu.sh \
#     --teacher math --size 2b --benchmarks all

set -euo pipefail

CODE_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd -P)"
PROJECT_ROOT="${AGENTIC_OPD_ROOT:-$(dirname -- "${CODE_ROOT}")}"

MODEL=""
PRETRAINED=0
TEACHER=""
SIZE="2b"
TEACHER_ROOT=""
BENCHMARKS="all"
NUM_SEEDS="4"
COMP_MATH_SEEDS="32"
SEEDS=""
BATCH_SIZE=""
RUN_NAME=""
EXTRA_ARGS=()

usage() {
  cat <<'EOF'
Usage:
  [GPU_ID=0,1,...] bash scripts/eval_gpu.sh --model PATH [options]
  [GPU_ID=0,1,...] bash scripts/eval_gpu.sh --pretrained [--size 2b|4b|9b] [options]
  [GPU_ID=0,1,...] bash scripts/eval_gpu.sh --teacher DOMAIN|CSV|all [--size 2b|4b|9b] [options]

Target Model Selection (choose one):
  --model, --checkpoint PATH Evaluate a trained checkpoint (checkpoints/<RUN>/global_step_<N>) or HF model dir
  --pretrained               Evaluate official pretrained base model (${PROJECT_ROOT}/models/pretrained_models/Qwen3.5-<SIZE>)
  --teacher DOMAIN|CSV|all   Evaluate released GRPO teacher(s): math, code, instruction_following, alfworld, webshop, searchqa, or 'all'
  --size 2b|4b|9b            Model scale used with --pretrained or --teacher (default: 2b)
  --teacher-root DIR         Override directory containing Qwen3.5-<SIZE>-GRPO-<DOMAIN> teachers

Evaluation Options:
  --benchmarks CSV           Benchmark names, domain groups (math,code,...), or 'all' (default: all)
  --num-seeds N              Seeds for regular benchmarks (default: 4)
  --comp-math-seeds M        Seeds for competition math aime24,aime25,hmmt25 (default: 32)
  --seeds CSV                Explicit seed list (e.g. 0,1,2,3); overrides --num-seeds & --comp-math-seeds
  --batch-size N             SearchQA concurrent environment batch size (default: 256)
  --run-name NAME            Evaluation result folder under results_eval/<NAME> (used as prefix when --teacher has multiple domains)
  --project-root PATH        Workspace root containing models/ and data/
  -h, --help                 Show this help message
EOF
}

to_abs_path() {
  local p="${1/#\~/${HOME}}"
  if [[ "${p}" != /* ]]; then
    p="${PWD}/${p}"
  fi
  if [[ -d "${p}" ]]; then
    (cd -- "${p}" && pwd -P)
  elif [[ -d "$(dirname -- "${p}")" ]]; then
    printf '%s/%s\n' "$(cd -- "$(dirname -- "${p}")" && pwd -P)" "$(basename -- "${p}")"
  else
    printf '%s\n' "${p}"
  fi
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --model|--checkpoint) MODEL="$2"; shift 2 ;;
    --pretrained) PRETRAINED=1; shift ;;
    --teacher) TEACHER="$2"; shift 2 ;;
    --size) SIZE="$(printf '%s' "$2" | tr '[:upper:]' '[:lower:]')"; shift 2 ;;
    --teacher-root) TEACHER_ROOT="$2"; shift 2 ;;
    --benchmarks) BENCHMARKS="$2"; shift 2 ;;
    --num-seeds) NUM_SEEDS="$2"; shift 2 ;;
    --comp-math-seeds) COMP_MATH_SEEDS="$2"; shift 2 ;;
    --seeds) SEEDS="$2"; shift 2 ;;
    --batch-size) BATCH_SIZE="$2"; shift 2 ;;
    --run-name|--run_name) RUN_NAME="$2"; shift 2 ;;
    --project-root) PROJECT_ROOT="$2"; shift 2 ;;
    -h|--help) usage; exit 0 ;;
    *) EXTRA_ARGS+=("$1"); shift ;;
  esac
done

PROJECT_ROOT="$(to_abs_path "${PROJECT_ROOT}")"
export AGENTIC_OPD_ROOT="${PROJECT_ROOT}"

TARGET_COUNT=0
[[ -n "${MODEL}" ]] && TARGET_COUNT=$((TARGET_COUNT + 1))
[[ "${PRETRAINED}" -eq 1 ]] && TARGET_COUNT=$((TARGET_COUNT + 1))
[[ -n "${TEACHER}" ]] && TARGET_COUNT=$((TARGET_COUNT + 1))
if [[ "${TARGET_COUNT}" -ne 1 ]]; then
  echo "[eval_gpu] ERROR: Specify exactly one of --model (or --checkpoint), --pretrained, or --teacher." >&2
  usage >&2
  exit 2
fi

case "${SIZE}" in
  2b) SIZE_TAG="2B" ;;
  4b) SIZE_TAG="4B" ;;
  9b) SIZE_TAG="9B" ;;
  *) echo "[eval_gpu] ERROR: Unsupported --size '${SIZE}' (expected 2b, 4b, or 9b)." >&2; exit 2 ;;
esac

TEACHER_ROOT="${TEACHER_ROOT:-${PROJECT_ROOT}/models/teacher_models}"
TEACHER_ROOT="$(to_abs_path "${TEACHER_ROOT}")"

canonical_teacher_domain() {
  local raw
  raw="$(printf '%s' "$1" | tr '[:upper:]' '[:lower:]')"
  case "${raw}" in
    math) echo "math|math" ;;
    code) echo "code|code" ;;
    instruction_following|if) echo "instruction_following|instruction_following" ;;
    alfworld) echo "alfworld|ALFWorld" ;;
    webshop) echo "webshop|WebShop" ;;
    searchqa|search) echo "searchqa|SearchQA" ;;
    *) echo "[eval_gpu] ERROR: Unknown teacher domain '$1' (expected math, code, instruction_following, alfworld, webshop, searchqa, or all)." >&2; exit 2 ;;
  esac
}

resolve_teacher_model_path() {
  local spec dom suf base
  spec="$(canonical_teacher_domain "$1")"
  dom="${spec%%|*}"
  suf="${spec##*|}"
  base="${TEACHER_ROOT}/Qwen3.5-${SIZE_TAG}-GRPO-${suf}"
  printf '%s|%s\n' "${dom}" "${base}"
}

if [[ -n "${TEACHER}" ]]; then
  if [[ "$(printf '%s' "${TEACHER}" | tr '[:upper:]' '[:lower:]')" == "all" ]]; then
    TEACHER_LIST=(math code instruction_following alfworld webshop searchqa)
  else
    IFS=',' read -r -a TEACHER_LIST <<<"${TEACHER}"
  fi
  CLEAN_TEACHERS=()
  for td in "${TEACHER_LIST[@]}"; do
    [[ -n "${td}" ]] && CLEAN_TEACHERS+=("${td}")
  done
  if [[ "${#CLEAN_TEACHERS[@]}" -eq 0 ]]; then
    echo "[eval_gpu] ERROR: Empty --teacher list." >&2
    exit 2
  fi
  if [[ "${#CLEAN_TEACHERS[@]}" -gt 1 ]]; then
    TS_TAG="$(date '+%Y%m%d_%H%M%S')"
    for td in "${CLEAN_TEACHERS[@]}"; do
      resolved_pair="$(resolve_teacher_model_path "${td}")"
      dom_slug="${resolved_pair%%|*}"
      dom_model="${resolved_pair##*|}"
      if [[ -n "${RUN_NAME}" ]]; then
        sub_run="${RUN_NAME}_${dom_slug}"
      else
        sub_run="eval_teacher_qwen3.5-${SIZE}_${dom_slug}_${TS_TAG}"
      fi
      FORWARD_ARGS=(
        --model "${dom_model}"
        --benchmarks "${BENCHMARKS}"
        --run-name "${sub_run}"
        --project-root "${PROJECT_ROOT}"
      )
      if [[ -n "${SEEDS}" ]]; then
        FORWARD_ARGS+=(--seeds "${SEEDS}")
      else
        FORWARD_ARGS+=(--num-seeds "${NUM_SEEDS}" --comp-math-seeds "${COMP_MATH_SEEDS}")
      fi
      [[ -n "${BATCH_SIZE}" ]] && FORWARD_ARGS+=(--batch-size "${BATCH_SIZE}")
      echo "[eval_gpu] Evaluating ${SIZE_TAG} ${dom_slug} teacher -> results_eval/${sub_run}"
      bash "${BASH_SOURCE[0]}" "${FORWARD_ARGS[@]}" ${EXTRA_ARGS[@]+"${EXTRA_ARGS[@]}"}
    done
    exit 0
  fi
  resolved_pair="$(resolve_teacher_model_path "${CLEAN_TEACHERS[0]}")"
  TEACHER_DOM_SLUG="${resolved_pair%%|*}"
  MODEL="${resolved_pair##*|}"
  AUTO_LABEL="teacher_qwen3.5-${SIZE}_${TEACHER_DOM_SLUG}"
elif [[ "${PRETRAINED}" -eq 1 ]]; then
  MODEL="${PROJECT_ROOT}/models/pretrained_models/Qwen3.5-${SIZE_TAG}"
  AUTO_LABEL="pretrained_qwen3.5-${SIZE}"
else
  MODEL="$(to_abs_path "${MODEL}")"
  AUTO_LABEL=""
fi

SEED_ARGS=()
if [[ -n "${SEEDS}" ]]; then
  SEED_ARGS+=(--seeds "${SEEDS}")
else
  SEED_ARGS+=(--num-seeds "${NUM_SEEDS}" --comp-math-seeds "${COMP_MATH_SEEDS}")
fi

if [[ -z "${BATCH_SIZE}" ]]; then
  BATCH_SIZE="256"
fi
BATCH_ARGS=(--batch-size "${BATCH_SIZE}")

if [[ -z "${RUN_NAME}" ]]; then
  if [[ -n "${AUTO_LABEL}" ]]; then
    _m_base="${AUTO_LABEL}"
  else
    _m_abs="${MODEL}"
    _m_base="$(basename -- "${_m_abs}")"
    _m_parent="$(basename -- "$(dirname -- "${_m_abs}")")"
    if [[ "${_m_base}" == "huggingface" && "$(basename -- "$(dirname -- "${_m_abs}")")" == "actor" ]]; then
      _step_dir="$(dirname -- "$(dirname -- "${_m_abs}")")"
      _m_base="$(basename -- "$(dirname -- "${_step_dir}")")_$(basename -- "${_step_dir}")"
    elif [[ "${_m_base}" == global_step_* || "${_m_base}" == iter_* ]]; then
      _m_base="${_m_parent}_${_m_base}"
    fi
  fi
  RUN_NAME="eval_${_m_base}_$(date '+%Y%m%d_%H%M%S')"
fi

exec bash "${CODE_ROOT}/scripts/mopd.sh" eval \
  --project-root "${PROJECT_ROOT}" \
  --model "${MODEL}" \
  --benchmarks "${BENCHMARKS}" \
  --run-name "${RUN_NAME}" \
  "${SEED_ARGS[@]}" \
  "${BATCH_ARGS[@]}" \
  ${EXTRA_ARGS[@]+"${EXTRA_ARGS[@]}"}
