#!/usr/bin/env bash
# Download official pretrained base models (Qwen/Qwen3.5-{2B,4B,9B} + intfloat/e5-base-v2)
# and optionally download/verify released 6-domain GRPO teacher checkpoints.
#
# Examples:
#   # Download official Qwen3.5-2B + e5-base-v2 from HuggingFace:
#   bash scripts/download_models.sh --size 2b
#
#   # Download official Qwen3.5-2B/4B/9B + e5-base-v2, and also fetch released teachers from mopdEvaluation:
#   bash scripts/download_models.sh --size all --teacher-org mopdEvaluation
#
#   # Use ModelScope or an HF mirror in Mainland China:
#   HF_ENDPOINT=https://hf-mirror.com bash scripts/download_models.sh --size 2b

set -euo pipefail

SIZE="2b"
TEACHER_ORG=""
HUB="hf"
VERIFY_TEACHERS=0
CODE_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd -P)"
PROJECT_ROOT="${AGENTIC_OPD_ROOT:-$(dirname -- "${CODE_ROOT}")}"

usage() {
  cat <<'EOF'
Usage: bash scripts/download_models.sh [options]

Options:
  --size 2b|4b|9b|all        Pretrained Qwen3.5 scale(s) to download (default: 2b; always includes e5-base-v2)
  --project-root PATH        Target workspace root containing models/ and data/ (default: parent directory of this repository)
  --teacher-org ORG          Optional HuggingFace/ModelScope org hosting Qwen3.5-<SIZE>-GRPO-<DOMAIN> teachers (e.g. mopdEvaluation)
  --with-teachers            Shorthand for --teacher-org mopdEvaluation
  --hub hf|modelscope        Model hub to download from (default: hf; honors HF_ENDPOINT mirror)
  --verify-teachers          Verify that all 6 domain teachers exist locally under models/teacher_models/
  -h, --help                 Show this help message
EOF
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --size) SIZE="$(printf '%s' "$2" | tr '[:upper:]' '[:lower:]')"; shift 2 ;;
    --project-root) PROJECT_ROOT="$2"; shift 2 ;;
    --teacher-org) TEACHER_ORG="$2"; shift 2 ;;
    --with-teachers) TEACHER_ORG="${TEACHER_ORG:-mopdEvaluation}"; shift ;;
    --hub) HUB="$(printf '%s' "$2" | tr '[:upper:]' '[:lower:]')"; shift 2 ;;
    --verify-teachers) VERIFY_TEACHERS=1; shift ;;
    -h|--help) usage; exit 0 ;;
    *) echo "Unknown option: $1" >&2; usage >&2; exit 2 ;;
  esac
done

case "${SIZE}" in
  2b) SIZES=("2B") ;;
  4b) SIZES=("4B") ;;
  9b) SIZES=("9B") ;;
  all) SIZES=("2B" "4B" "9B") ;;
  *) echo "Unsupported --size '${SIZE}' (expected 2b, 4b, 9b, or all)" >&2; exit 2 ;;
esac

PY_BIN=""
for _cand in \
  "${AGENTIC_OPD_ENV:-}/bin/python" \
  "${PROJECT_ROOT}/conda-envs/mopd_eval/bin/python" \
  "/tmp/mopd-tpu-venv/bin/python" \
  "$(command -v python3 || true)"; do
  if [[ -n "${_cand}" && -x "${_cand}" ]]; then
    PY_BIN="${_cand}"
    break
  fi
done
if [[ -z "${PY_BIN}" ]]; then
  echo "ERROR: Python interpreter not found. Run setup_env_gpu.sh or setup_env_tpu.sh first." >&2
  exit 1
fi

download_repo() {
  local repo_id="$1"
  local dest_dir="$2"
  if [[ -f "${dest_dir}/config.json" ]] && compgen -G "${dest_dir}/*.safetensors" >/dev/null; then
    echo "[download_models] Already present: ${dest_dir}"
    return 0
  fi
  mkdir -p -- "${dest_dir}"
  echo "[download_models] Downloading ${repo_id} (${HUB}) -> ${dest_dir}"
  "${PY_BIN}" - "${HUB}" "${repo_id}" "${dest_dir}" <<'PYDL'
import sys
hub, repo_id, dest_dir = sys.argv[1], sys.argv[2], sys.argv[3]
ignore = ["*.bin", "*.pt", "*.onnx", "*.ot", "*.msgpack", "onnx/*", "openvino/*"]
if hub == "modelscope":
    from modelscope.hub.snapshot_download import snapshot_download
    snapshot_download(model_id=repo_id, local_dir=dest_dir, ignore_file_pattern=ignore)
else:
    import inspect
    from huggingface_hub import snapshot_download
    kwargs = dict(repo_id=repo_id, local_dir=dest_dir, ignore_patterns=ignore)
    if "local_dir_use_symlinks" in inspect.signature(snapshot_download).parameters:
        kwargs["local_dir_use_symlinks"] = False
    snapshot_download(**kwargs)
PYDL
}

# 1. Official E5 retriever encoder (used by SearchQA)
E5_REPO="intfloat/e5-base-v2"
[[ "${HUB}" == "modelscope" ]] && E5_REPO="AI-ModelScope/e5-base-v2"
download_repo "${E5_REPO}" "${PROJECT_ROOT}/models/e5-base-v2"

# 2. Official Qwen3.5 pretrained student/reference base models
for sz in "${SIZES[@]}"; do
  download_repo "Qwen/Qwen3.5-${sz}" "${PROJECT_ROOT}/models/pretrained_models/Qwen3.5-${sz}"
done

# 3. Optional download or verification of the 6 domain GRPO teacher checkpoints
TEACHER_SUFFIXES=("math" "code" "instruction_following" "ALFWorld" "WebShop" "SearchQA")
if [[ -n "${TEACHER_ORG}" ]]; then
  for sz in "${SIZES[@]}"; do
    for dom_suf in "${TEACHER_SUFFIXES[@]}"; do
      t_dir="${PROJECT_ROOT}/models/teacher_models/Qwen3.5-${sz}-GRPO-${dom_suf}"
      download_repo "${TEACHER_ORG}/Qwen3.5-${sz}-GRPO-${dom_suf}" "${t_dir}"
    done
  done
fi

if [[ "${VERIFY_TEACHERS}" -eq 1 || -n "${TEACHER_ORG}" ]]; then
  missing=0
  for sz in "${SIZES[@]}"; do
    for dom_suf in "${TEACHER_SUFFIXES[@]}"; do
      base_t="${PROJECT_ROOT}/models/teacher_models/Qwen3.5-${sz}-GRPO-${dom_suf}"
      if [[ -f "${base_t}/config.json" ]]; then
        echo "[download_models] Verified teacher: ${base_t}"
      else
        echo "[download_models] MISSING teacher: ${base_t}" >&2
        missing=1
      fi
    done
  done
  if [[ "${missing}" -ne 0 ]]; then
    exit 1
  fi
fi

echo "[download_models] Done. Models directory: ${PROJECT_ROOT}/models"
