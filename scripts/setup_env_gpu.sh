#!/usr/bin/env bash
# Build or verify the standalone GPU Python 3.12 + OpenJDK 11 + CUDA 12.8 + PyTorch 2.10 + vLLM 0.19.1 runtime
# from public conda-forge & PyPI (no offline conda-envs-pack archive required).
#
# Usage:
#   bash scripts/setup_env_gpu.sh            # Create or reuse ${AGENTIC_OPD_ENV}
#   bash scripts/setup_env_gpu.sh --check    # Verify existing GPU environment only
#   bash scripts/setup_env_gpu.sh --rebuild  # Recreate from scratch

set -euo pipefail

MODE="ensure"
if [[ $# -gt 1 ]]; then
  echo "Usage: bash ${BASH_SOURCE[0]} [--check|--rebuild]" >&2
  exit 2
elif [[ $# -eq 1 ]]; then
  case "$1" in
    --check) MODE="check" ;;
    --rebuild) MODE="rebuild" ;;
    -h|--help)
      echo "Usage: bash ${BASH_SOURCE[0]} [--check|--rebuild]"
      exit 0
      ;;
    *) echo "Unknown flag: $1 (expected --check or --rebuild)" >&2; exit 2 ;;
  esac
fi

CODE_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd -P)"
PROJECT_ROOT="${AGENTIC_OPD_ROOT:-$(dirname -- "${CODE_ROOT}")}"
ENV_PREFIX="${AGENTIC_OPD_ENV:-${PROJECT_ROOT}/conda-envs/mopd_eval}"
PY="${ENV_PREFIX}/bin/python"
JDK_HOME=""
JVM_SO=""

resolve_jvm() {
  local cand
  for cand in "${ENV_PREFIX}" "${ENV_PREFIX}/lib/jvm"; do
    if [[ -f "${cand}/lib/server/libjvm.so" ]]; then
      JDK_HOME="${cand}"
      JVM_SO="${cand}/lib/server/libjvm.so"
      return 0
    fi
  done
  JDK_HOME=""
  JVM_SO=""
  return 1
}

log() {
  echo "[$(date '+%Y-%m-%d %H:%M:%S')] [setup_env_gpu] $*"
}

check_gpu_env() {
  local verbose="${1:-0}"
  [[ -x "${PY}" ]] || return 1
  resolve_jvm || return 1
  local _cmd=(
    env
    "JAVA_HOME=${JDK_HOME}"
    "JVM_PATH=${JVM_SO}"
    "LD_LIBRARY_PATH=$(dirname -- "${JVM_SO}"):${ENV_PREFIX}/lib${LD_LIBRARY_PATH:+:${LD_LIBRARY_PATH}}"
    "PYTHONNOUSERSITE=1"
    "PYTHONDONTWRITEBYTECODE=1"
    "${PY}" -B -c '
from importlib.metadata import version
import torch, torchvision, torchaudio, vllm, ray, transformers, safetensors
import flash_attn, flash_attn_2_cuda, fla, tilelang, causal_conv1d, torchdata, qwen_vl_utils
import hydra, datasets, pandas, pyarrow, tensordict, math_verify
import evalplus, pebble, langdetect, nltk, syllapy, emoji, immutabledict
import textworld, gymnasium, jericho
import gym, selenium, onnxruntime, spacy, bs4, flask, thefuzz, cleantext, pyserini, jnius
import faiss, fastapi, uvicorn, requests
from vllm.model_executor.models import ModelRegistry
from vllm.v1.structured_output.utils import Cache
assert "Qwen3_5ForConditionalGeneration" in ModelRegistry.get_supported_archs()
assert version("gym") == "0.24.0", version("gym")
assert version("pyserini") == "0.17.0", version("pyserini")
assert version("nltk") == "3.10.0", version("nltk")
spacy.load("en_core_web_sm")
if torch.cuda.is_available() and hasattr(faiss, "StandardGpuResources") and faiss.get_num_gpus() > 0:
    import numpy as np
    co = faiss.GpuClonerOptions()
    co.useFloat16 = True
    res = faiss.StandardGpuResources()
    res.setTempMemory(16 * 1024 * 1024)
    idx = faiss.index_cpu_to_gpu(res, 0, faiss.IndexFlatL2(4), co)
    v = np.zeros((1, 4), dtype="float32")
    idx.add(v)
    idx.search(v, 1)
'
  )
  if [[ "${verbose}" == "1" ]]; then
    "${_cmd[@]}" >/dev/null
  else
    "${_cmd[@]}" >/dev/null 2>&1
  fi
}

if [[ "${MODE}" == "check" ]]; then
  if check_gpu_env 1; then
    log "OK: GPU environment at ${ENV_PREFIX} is healthy."
    exit 0
  else
    log "NOT READY: GPU environment at ${ENV_PREFIX} is missing or incomplete."
    exit 1
  fi
fi

if [[ "${MODE}" == "rebuild" && -d "${ENV_PREFIX}" ]]; then
  log "Removing existing ${ENV_PREFIX} for clean rebuild..."
  rm -rf -- "${ENV_PREFIX}"
fi

if check_gpu_env; then
  log "Reusing healthy GPU environment at ${ENV_PREFIX}"
  exit 0
fi

CONDA_BIN=""
for _cand in mamba micromamba conda; do
  if command -v "${_cand}" >/dev/null 2>&1; then
    CONDA_BIN="${_cand}"
    break
  fi
done
if [[ -z "${CONDA_BIN}" ]]; then
  cat >&2 <<'EOF'
[setup_env_gpu] ERROR: Neither conda, mamba, nor micromamba was found on PATH.
Install Miniforge first (Linux x86_64):
  curl -fsSL https://github.com/conda-forge/miniforge/releases/latest/download/Miniforge3-Linux-x86_64.sh -o /tmp/miniforge.sh
  bash /tmp/miniforge.sh -b -p "$HOME/miniforge3"
  export PATH="$HOME/miniforge3/bin:$PATH"
Then re-run: bash scripts/setup_env_gpu.sh
EOF
  exit 1
fi

mkdir -p -- "$(dirname -- "${ENV_PREFIX}")"
log "Step 1/6: Creating Python 3.12 + OpenJDK 11 + CUDA 12.8 nvcc prefix at ${ENV_PREFIX} via ${CONDA_BIN}..."
if [[ ! -x "${PY}" ]]; then
  "${CONDA_BIN}" create -y -p "${ENV_PREFIX}" -c conda-forge --override-channels \
    python=3.12 pip wheel setuptools "openjdk=11" "nodejs>=18" git \
    gcc_linux-64 gxx_linux-64 "cuda-nvcc=12.8"
fi

if ! resolve_jvm; then
  log "ERROR: OpenJDK 11 libjvm.so not found under ${ENV_PREFIX} or ${ENV_PREFIX}/lib/jvm" >&2
  exit 1
fi
export JAVA_HOME="${JDK_HOME}"
export JVM_PATH="${JVM_SO}"
export CUDA_HOME="${CUDA_HOME:-${ENV_PREFIX}}"
export CUDA_PATH="${CUDA_HOME}"
export PATH="${ENV_PREFIX}/bin:${PATH}"
export CPATH="${JAVA_HOME}/include:${JAVA_HOME}/include/linux${CPATH:+:${CPATH}}"
export LDFLAGS="-L$(dirname -- "${JVM_SO}")${LDFLAGS:+ ${LDFLAGS}}"
export LD_LIBRARY_PATH="$(dirname -- "${JVM_SO}"):${ENV_PREFIX}/lib${LD_LIBRARY_PATH:+:${LD_LIBRARY_PATH}}"
CUDA_TARGET_DIR="${CUDA_HOME}/targets/$(uname -m)-linux"
if [[ -d "${CUDA_TARGET_DIR}/include" ]]; then
  export CPATH="${CUDA_TARGET_DIR}/include${CPATH:+:${CPATH}}"
fi
if [[ -d "${CUDA_TARGET_DIR}/lib" ]]; then
  export LIBRARY_PATH="${CUDA_TARGET_DIR}/lib${LIBRARY_PATH:+:${LIBRARY_PATH}}"
  export LDFLAGS="-L${CUDA_TARGET_DIR}/lib ${LDFLAGS}"
fi
export PIP_DISABLE_PIP_VERSION_CHECK=1
export MAX_JOBS="${MAX_JOBS:-8}"

PIP_INSTALL=("${PY}" -m pip install --no-cache-dir)

log "Step 2/6: Installing PyTorch 2.10.0 (CUDA 12.8), vLLM 0.19.1 & Qwen3.5/FlashAttn extensions..."
"${PIP_INSTALL[@]}" --index-url https://download.pytorch.org/whl/cu128 \
  torch==2.10.0 torchvision==0.25.0 torchaudio==2.10.0
"${PIP_INSTALL[@]}" \
  "vllm==0.19.1" "ray[default]==2.50.0" "transformers==5.13.0" \
  "accelerate>=1.10.0" "safetensors>=0.6.0" \
  "flashinfer-python==0.6.6" "flashinfer-cubin==0.6.6" \
  "flash-linear-attention==0.5.2" "tilelang==0.1.13" "torchdata==0.11.0" "qwen-vl-utils==0.0.14" \
  ninja psutil
if ! "${PY}" -B -c 'import causal_conv1d' >/dev/null 2>&1; then
  CAUSAL_WHL="https://github.com/Dao-AILab/causal-conv1d/releases/download/v1.7.0/causal_conv1d-1.7.0%2Bcu12torch2.10cxx11abiTRUE-cp312-cp312-linux_x86_64.whl"
  if [[ "$(uname -m)" != "x86_64" ]] || ! "${PIP_INSTALL[@]}" --retries 0 --resume-retries 0 --timeout 10 "${CAUSAL_WHL}"; then
    CAUSAL_CONV1D_FORCE_BUILD=TRUE "${PIP_INSTALL[@]}" --no-build-isolation "causal-conv1d==1.7.0"
  fi
fi
if ! "${PY}" -B -c 'import flash_attn, flash_attn_2_cuda' >/dev/null 2>&1; then
  FLASH_ATTENTION_FORCE_BUILD=TRUE "${PIP_INSTALL[@]}" --no-build-isolation "flash-attn==2.8.3"
fi

log "Step 3/6: Installing FAISS (GPU CUDA 12 with CPU fallback)..."
if ! "${PIP_INSTALL[@]}" "faiss-gpu>=1.15.0"; then
  log "WARN: faiss-gpu>=1.15.0 wheel unavailable on this platform; falling back to faiss-cpu."
  "${PIP_INSTALL[@]}" faiss-cpu
fi

log "Step 4/6: Installing 6-domain training, environment & 14-benchmark grading packages..."
"${PIP_INSTALL[@]}" \
  hydra-core omegaconf datasets pandas pyarrow codetiming dill \
  peft wandb pylatexenc jsonlines "huggingface_hub>=0.34.0" \
  math-verify==0.9.0 "tensordict>=0.8.0,<=0.10.0,!=0.9.0" \
  evalplus==0.3.1 pebble attrs langdetect nltk==3.10.0 syllapy emoji absl-py immutabledict \
  "textworld[pddl]" alfworld==0.4.2 gymnasium==0.29.1 networkx termcolor h5py jericho \
  gym==0.24.0 selenium onnxruntime pyjnius "spacy==3.8.14" beautifulsoup4 flask \
  thefuzz clean-text rank-bm25 scikit-learn rich fastapi uvicorn requests tqdm

log "Step 5/6: Installing Java-11-compatible pyserini==0.17.0 & spaCy en_core_web_sm..."
"${PIP_INSTALL[@]}" --no-deps pyserini==0.17.0
if ! "${PY}" -B -c 'import spacy; spacy.load("en_core_web_sm")' >/dev/null 2>&1; then
  "${PY}" -m spacy download en_core_web_sm >/dev/null
fi

log "Step 6/6: Verifying complete GPU runtime..."
if ! check_gpu_env 1; then
  log "ERROR: Post-install verification failed for ${ENV_PREFIX}"
  exit 1
fi

log "GPU environment ready at ${ENV_PREFIX}."
