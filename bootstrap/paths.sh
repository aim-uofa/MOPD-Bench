#!/usr/bin/env bash
# Source this before every project process. Never changes HOME or old resources.
export AGENTIC_OPD_CODE_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd -P)"
export AGENTIC_OPD_ROOT="${AGENTIC_OPD_ROOT:-$(cd -- "${AGENTIC_OPD_CODE_ROOT}/.." && pwd -P)}"
export AGENTIC_OPD_ENV="${AGENTIC_OPD_ENV:-${AGENTIC_OPD_ROOT}/conda-envs/mopd_eval}"
if [[ -d "${AGENTIC_OPD_ROOT}/conda-envs/cuda-toolkit" ]]; then
  export CUDA_HOME="${AGENTIC_OPD_ROOT}/conda-envs/cuda-toolkit"
elif [[ -x "${AGENTIC_OPD_ENV}/bin/nvcc" ]]; then
  export CUDA_HOME="${AGENTIC_OPD_ENV}"
else
  export CUDA_HOME="${CUDA_HOME:-${AGENTIC_OPD_ROOT}/conda-envs/cuda-toolkit}"
fi
export CUDA_PATH="${CUDA_HOME}"
export CONDA_PREFIX="${AGENTIC_OPD_ENV}"
export PATH="${AGENTIC_OPD_ENV}/bin:${CUDA_HOME}/bin:${PATH}"
export PYTHONPATH="${AGENTIC_OPD_CODE_ROOT}"
export PYTHONNOUSERSITE=1
export PYTHONDONTWRITEBYTECODE=1
export PYTHONUNBUFFERED=1
export PYTHONPYCACHEPREFIX="${AGENTIC_OPD_ROOT}/cache/pycache"
export XDG_CACHE_HOME="${AGENTIC_OPD_ROOT}/cache/xdg"
export XDG_CONFIG_HOME="${AGENTIC_OPD_ROOT}/cache/config"
export XDG_DATA_HOME="${AGENTIC_OPD_ROOT}/cache/xdg-data"
export XDG_STATE_HOME="${AGENTIC_OPD_ROOT}/cache/xdg-state"
export PIP_CACHE_DIR="${AGENTIC_OPD_ROOT}/cache/pip"
export PIP_DISABLE_PIP_VERSION_CHECK=1
export CONDA_PKGS_DIRS="${AGENTIC_OPD_ROOT}/cache/conda-pkgs"
export HF_HOME="${AGENTIC_OPD_ROOT}/cache/huggingface"
export HF_HUB_CACHE="${HF_HOME}/hub"
export HUGGINGFACE_HUB_CACHE="${HF_HUB_CACHE}"
export HF_DATASETS_CACHE="${HF_HOME}/datasets"
export HF_ASSETS_CACHE="${HF_HOME}/assets"
export HF_XET_CACHE="${HF_HOME}/xet"
export HF_HUB_DISABLE_TELEMETRY=1
export HF_HUB_OFFLINE=1
export HF_DATASETS_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export AGENTIC_OPD_OFFLINE=1
export HUMANEVAL_OVERRIDE_PATH="${AGENTIC_OPD_ROOT}/data/evalplus/HumanEvalPlus-v0.1.10.jsonl"
export MBPP_OVERRIDE_PATH="${AGENTIC_OPD_ROOT}/data/evalplus/MbppPlus-v0.2.0.jsonl"
export TORCH_HOME="${AGENTIC_OPD_ROOT}/cache/torch"
export TORCH_EXTENSIONS_DIR="${AGENTIC_OPD_ROOT}/cache/torch-extensions"
# Generated Python modules need local filesystem semantics, not a CPFS cache.
# Use the numeric user ID for isolation and reuse across runs; create on demand.
# Keep in sync with opd/runtime.py, including overriding inherited cache paths.
export TORCHINDUCTOR_CACHE_DIR="/tmp/mopd-torchinductor-${UID}"
# Triton also reads compiled kernels at generation time. Keep them off CPFS;
# an explicit project override can isolate concurrently running jobs.
export TRITON_CACHE_DIR="${OPD_TRITON_CACHE_DIR:-/tmp/mopd-triton-${UID}}"
export TILELANG_CACHE_DIR="${AGENTIC_OPD_ROOT}/cache/tilelang"
export TILELANG_TMP_DIR="${AGENTIC_OPD_ROOT}/tmp/tilelang"
# FlashInfer appends .cache/flashinfer to WORKSPACE_BASE; FLASHINFER_CACHE_DIR
# itself is a Python constant, not an environment override in version 0.6.6.
export FLASHINFER_WORKSPACE_BASE="${AGENTIC_OPD_ROOT}/cache/flashinfer-workspace"
export FLASHINFER_CUBIN_DIR="${AGENTIC_OPD_ROOT}/cache/flashinfer-cubins"
export CUTE_DSL_CACHE_DIR="${AGENTIC_OPD_ROOT}/cache/cutlass"
export TVM_FFI_CACHE_DIR="${AGENTIC_OPD_ROOT}/cache/tvm-ffi"
export TEST_DATA_ROOT_PATH="${AGENTIC_OPD_ROOT}/cache/tvm-test-data"
export CUDA_CACHE_PATH="${AGENTIC_OPD_ROOT}/cache/cuda"
export VLLM_CACHE_ROOT="${AGENTIC_OPD_ROOT}/cache/vllm"
export VLLM_CONFIG_ROOT="${AGENTIC_OPD_ROOT}/cache/vllm-config"
export VLLM_USAGE_STATS_ENABLED=0
# These launchers run on one host; avoid vLLM's external-IP route probe.
export VLLM_HOST_IP=127.0.0.1
# vLLM uses Unix sockets: CPFS and other shared filesystems may not support them.
export VLLM_RPC_BASE_PATH="${VLLM_RPC_BASE_PATH:-/tmp/mopd-vllm}"
export RAY_USAGE_STATS_ENABLED=0
# Bound parallel worker startup for ALFWorld/WebShop environment pools.
# Ray reads this when the session starts; validation reuses the training session.
export RAY_worker_maximum_startup_concurrency="${RAY_worker_maximum_startup_concurrency:-16}"
# Hide this repeated advisory in the driver only; retain disk checks and raw logs.
# Keep in sync with opd/runtime.py and set before any import of Ray.
export RAY_DEDUP_LOGS=1
export RAY_DEDUP_LOGS_SKIP_REGEX='file_system_monitor\.cc:\d+: .* is over \d+(?:\.\d+)?% full, available space: .* Object creation will fail if spilling is required\.'
export NUMBA_CACHE_DIR="${AGENTIC_OPD_ROOT}/cache/numba"
export MPLCONFIGDIR="${AGENTIC_OPD_ROOT}/cache/matplotlib"
export WANDB_DIR="${AGENTIC_OPD_ROOT}/logs/wandb"
export WANDB_CACHE_DIR="${AGENTIC_OPD_ROOT}/cache/wandb"
export WANDB_CONFIG_DIR="${AGENTIC_OPD_ROOT}/cache/wandb-config"
export WANDB_MODE="${WANDB_MODE:-disabled}"
# Native libraries such as Fast Downward need local temporary-file semantics.
export TMPDIR="/tmp/mopd-tmp"
export TMP="${TMPDIR}"
export TEMP="${TMPDIR}"
# Keep this short: Ray session names and plasma sockets have a 107-byte limit.
export RAY_TMPDIR="${OPD_RAY_TMPDIR:-/tmp/mopd-ray}"
export ALFWORLD_DATA="${AGENTIC_OPD_ROOT}/data/alfworld"
export NLTK_DATA="${AGENTIC_OPD_ROOT}/data/nltk"
if [[ ! -f "${AGENTIC_OPD_ENV}/lib/server/libjvm.so" && -f "${AGENTIC_OPD_ENV}/lib/jvm/lib/server/libjvm.so" ]]; then
  export JAVA_HOME="${AGENTIC_OPD_ENV}/lib/jvm"
else
  export JAVA_HOME="${AGENTIC_OPD_ENV}"
fi
# Pin PyJNIus and child-process library lookup to the bundled Java 11 JVM.
export JVM_PATH="${JAVA_HOME}/lib/server/libjvm.so"
if [[ -f "${AGENTIC_OPD_ENV}/lib/libstdc++.so.6" ]]; then
  export LD_LIBRARY_PATH="${JAVA_HOME}/lib/server:${AGENTIC_OPD_ENV}/lib${LD_LIBRARY_PATH:+:${LD_LIBRARY_PATH}}"
else
  export LD_LIBRARY_PATH="${JAVA_HOME}/lib/server${LD_LIBRARY_PATH:+:${LD_LIBRARY_PATH}}"
fi
export JAVA_TOOL_OPTIONS="-Djava.io.tmpdir=${TMPDIR} -Djava.util.prefs.userRoot=${AGENTIC_OPD_ROOT}/cache/java-prefs -XX:-UsePerfData"
export TOKENIZERS_PARALLELISM=false
export NCCL_CUMEM_ENABLE=0
export HYDRA_FULL_ERROR=1
export DO_NOT_TRACK=1
# Libraries create their own cache/config directories when used. tempfile and
# native tools need an existing local TMPDIR, including on CPFS workspaces.
# vLLM also needs its local IPC directory to exist before binding a socket.
# Setup, log writers and dataset preparers create their destinations themselves.
mkdir -p -- "${TMPDIR}" "${VLLM_RPC_BASE_PATH}"
