#!/usr/bin/env bash
# One-click TPU MOPD training launcher supporting all 10 registered methods and
# Qwen3.5-{2B,4B,9B} across single-host TPUs (v4-8 / v5e-8 / v6e-8 / v5p-8) and
# multi-host TPU slices (v4-16 / v5p-16 / v7x). Symmetric CLI with scripts/train_gpu.sh.
#
# Examples:
#   # Single-host TPU VM:
#   bash scripts/train_tpu.sh \
#     --size 2b --method vanilla_opd_sampled_token \
#     --steps 300 --save-every 20 --keep-checkpoints 3 \
#     --run-name mopd_tpu_2b_vanilla
#
#   # Multi-host Cloud TPU VM (run the exact same command on all workers):
#   gcloud compute tpus tpu-vm ssh <TPU_NAME> --zone=<ZONE> --worker=all \
#     --command="cd /shared/mopd_workspace/MOPD-Bench && bash scripts/train_tpu.sh \
#       --size 4b --method vanilla_opd_sampled_token --steps 300 --save-every 20 --keep-checkpoints 3 \
#       --run-name mopd_tpu_4b_vanilla"

set -euo pipefail

CODE_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd -P)"
PROJECT_ROOT="${AGENTIC_OPD_ROOT:-$(dirname -- "${CODE_ROOT}")}"

SIZE="2b"
METHOD="vanilla_opd_sampled_token"
DOMAINS="math,code,instruction_following,alfworld,webshop,searchqa"
STUDENT=""
TEACHER_ROOT=""
REFERENCE=""
RUN_NAME=""
STEPS="300"
SAVE_EVERY="20"
KEEP_CHECKPOINTS="3"
BATCH_SIZE="32"
LR="1e-6"
TOP_K="32"
SLIM_OLD=0
RESUME=""
EXTRA_ARGS=()

usage() {
  cat <<'EOF'
Usage: bash scripts/train_tpu.sh [options] [extra mopd_tpu.sh train args...]

Options:
  --size 2b|4b|9b            Model scale (default: 2b)
  --method NAME              Distillation method among the 10 registered methods (default: vanilla_opd_sampled_token)
  --domains CSV              Ordered comma-separated training domains (default: all 6 domains)
  --steps N                  Total global training steps (default: 300)
  --save-every N             Checkpoint saving interval in steps (default: 20)
  --keep-checkpoints N       Maximum number of full checkpoints to keep (default: 3)
  --slim-old-checkpoints     Keep HF weights for all saved steps while pruning old optimizer states beyond --keep-checkpoints
  --batch-size N             Global prompts per training step (default: 32)
  --lr FLOAT                 Learning rate (default: 1e-6)
  --top-k N                  Distillation top-K candidate support size (default: 32)
  --student PATH             Override pretrained student HF checkpoint path
  --teacher-root DIR         Override directory containing Qwen3.5-<SIZE>-GRPO-<DOMAIN> teachers
  --reference PATH           Override frozen reference base model (auto-filled for exopd/mopd_router/trust_mopd)
  --run-name NAME            Experiment name (default: mopd_tpu_qwen3.5-<size>_<method>)
  --resume auto|PATH         Resume from latest saved global_step_* ('auto') or explicit checkpoint path
  --project-root PATH        Workspace root containing models/ and data/
  -h, --help                 Show this help message
EOF
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --size) SIZE="$(printf '%s' "$2" | tr '[:upper:]' '[:lower:]')"; shift 2 ;;
    --method) METHOD="$2"; shift 2 ;;
    --domains) DOMAINS="$2"; shift 2 ;;
    --steps) STEPS="$2"; shift 2 ;;
    --save-every) SAVE_EVERY="$2"; shift 2 ;;
    --keep-checkpoints) KEEP_CHECKPOINTS="$2"; shift 2 ;;
    --slim-old-checkpoints) SLIM_OLD=1; shift ;;
    --batch-size) BATCH_SIZE="$2"; shift 2 ;;
    --lr) LR="$2"; shift 2 ;;
    --top-k) TOP_K="$2"; shift 2 ;;
    --student) STUDENT="$2"; shift 2 ;;
    --teacher-root) TEACHER_ROOT="$2"; shift 2 ;;
    --reference) REFERENCE="$2"; shift 2 ;;
    --run-name|--run_name) RUN_NAME="$2"; shift 2 ;;
    --resume) RESUME="$2"; shift 2 ;;
    --project-root) PROJECT_ROOT="$2"; shift 2 ;;
    -h|--help) usage; exit 0 ;;
    *) EXTRA_ARGS+=("$1"); shift ;;
  esac
done

case "${SIZE}" in
  2b) SIZE_TAG="2B" ;;
  4b) SIZE_TAG="4B" ;;
  9b) SIZE_TAG="9B" ;;
  *) echo "Unsupported --size '${SIZE}' (expected 2b, 4b, or 9b)" >&2; exit 2 ;;
esac

export AGENTIC_OPD_ROOT="${PROJECT_ROOT}"
export AGENTIC_OPD_ENV="${AGENTIC_OPD_ENV:-/tmp/mopd-tpu-venv}"
if [[ ! -x "${AGENTIC_OPD_ENV}/bin/python" && " ${EXTRA_ARGS[*]:-} " != *" --dry-run "* ]]; then
  bash "${CODE_ROOT}/scripts/setup_env_tpu.sh"
fi

STUDENT="${STUDENT:-${PROJECT_ROOT}/models/pretrained_models/Qwen3.5-${SIZE_TAG}}"
TEACHER_ROOT="${TEACHER_ROOT:-${PROJECT_ROOT}/models/teacher_models}"
METHOD_SLUG="${METHOD#vanilla_opd_}"
RUN_NAME="${RUN_NAME:-mopd_tpu_qwen3.5-${SIZE}_${METHOD_SLUG}}"

resolve_teacher_dir() {
  local dom="$1"
  local suf=""
  case "${dom}" in
    math) suf="math" ;;
    code) suf="code" ;;
    instruction_following|if) dom="instruction_following"; suf="instruction_following" ;;
    alfworld) suf="ALFWorld" ;;
    webshop) suf="WebShop" ;;
    searchqa|search) dom="searchqa"; suf="SearchQA" ;;
    *) echo "Unknown domain '${dom}'" >&2; exit 2 ;;
  esac
  local base="${TEACHER_ROOT}/Qwen3.5-${SIZE_TAG}-GRPO-${suf}"
  printf '%s=%s\n' "${dom}" "${base}"
}

TEACHER_ARGS=()
IFS=',' read -r -a DOM_LIST <<<"${DOMAINS}"
for d in "${DOM_LIST[@]}"; do
  [[ -n "${d}" ]] || continue
  TEACHER_ARGS+=(--teacher "$(resolve_teacher_dir "${d}")")
done

REF_ARGS=()
if [[ -n "${REFERENCE}" ]]; then
  REF_ARGS=(--reference "${REFERENCE}")
else
  case "${METHOD}" in
    exopd|mopd_router|trust_mopd)
      REF_ARGS=(--reference "${STUDENT}")
      ;;
  esac
fi

SLIM_ARGS=()
[[ "${SLIM_OLD}" -eq 1 ]] && SLIM_ARGS=(--slim-old-checkpoints)

RESUME_ARGS=()
if [[ "${RESUME}" == "auto" ]]; then
  CKPT_BASE="${PROJECT_ROOT}/checkpoints/${RUN_NAME}"
  if [[ -d "${CKPT_BASE}" ]]; then
    LATEST_CKPT="$(find "${CKPT_BASE}" -maxdepth 1 -type d -name 'global_step_*' | awk -F_ '{print $NF, $0}' | sort -n | tail -n 1 | cut -d' ' -f2-)"
    if [[ -n "${LATEST_CKPT}" && -f "${LATEST_CKPT}/runner.json" ]]; then
      echo "[train_tpu] Auto-resuming from ${LATEST_CKPT}"
      RESUME_ARGS=(--resume "${LATEST_CKPT}")
    fi
  fi
elif [[ -n "${RESUME}" ]]; then
  RESUME_ARGS=(--resume "${RESUME}")
fi

exec bash "${CODE_ROOT}/scripts/mopd_tpu.sh" train \
  --project-root "${PROJECT_ROOT}" \
  --method "${METHOD}" \
  --student "${STUDENT}" \
  --domains "${DOMAINS}" \
  "${TEACHER_ARGS[@]}" \
  "${REF_ARGS[@]}" \
  --run-name "${RUN_NAME}" \
  --steps "${STEPS}" \
  --batch-size "${BATCH_SIZE}" \
  --lr "${LR}" \
  --top-k "${TOP_K}" \
  --save-every "${SAVE_EVERY}" \
  --keep-checkpoints "${KEEP_CHECKPOINTS}" \
  "${SLIM_ARGS[@]}" \
  "${RESUME_ARGS[@]}" \
  "${EXTRA_ARGS[@]}"
