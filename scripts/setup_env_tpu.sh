#!/usr/bin/env bash
# Build or verify the standalone TPU Python 3.12 + OpenJDK 11 runtime on any
# Google Cloud TPU VM (v4 / v5e / v5p / v6e / v7x) or GKE TPU pod.
# Run once on each TPU worker host; subsequent launches reuse /tmp/mopd-tpu-venv in ~2s.
#
# Usage:
#   bash scripts/setup_env_tpu.sh            # Create or reuse ${AGENTIC_OPD_ENV:-/tmp/mopd-tpu-venv}
#   bash scripts/setup_env_tpu.sh --check    # Verify existing TPU environment only
#   bash scripts/setup_env_tpu.sh --rebuild  # Force clean rebuild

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
VENV="${AGENTIC_OPD_ENV:-/tmp/mopd-tpu-venv}"
PY="${VENV}/bin/python"
VENV_JVM="${VENV}/lib/server/libjvm.so"
CONSTRAINTS="/tmp/mopd-tpu-constraints-$$.txt"

log() {
  echo "[$(date '+%Y-%m-%d %H:%M:%S')] [setup_env_tpu] [host=$(hostname)] $*"
}

resolve_or_install_jdk11() {
  if [[ -f "${VENV_JVM}" ]]; then
    local real_jvm
    real_jvm="$(readlink -f "${VENV_JVM}" 2>/dev/null || printf '%s' "${VENV_JVM}")"
    echo "$(cd -- "$(dirname -- "${real_jvm}")/../.." && pwd -P)"
    return 0
  fi
  local cand
  for cand in \
    "${OPD_JAVA_HOME:-}" \
    "${PROJECT_ROOT}/conda-envs/mopd_eval" \
    "${JAVA_HOME:-}" \
    /usr/lib/jvm/java-11-openjdk-amd64 \
    /usr/lib/jvm/java-11-openjdk \
    /usr/lib/jvm/default-java; do
    if [[ -n "${cand}" && -f "${cand}/lib/server/libjvm.so" ]]; then
      echo "${cand}"
      return 0
    elif [[ -n "${cand}" && -f "${cand}/lib/jvm/lib/server/libjvm.so" ]]; then
      echo "${cand}/lib/jvm"
      return 0
    fi
  done
  if command -v apt-get >/dev/null 2>&1; then
    if [[ "${EUID:-$(id -u)}" -eq 0 ]]; then
      log "Installing openjdk-11-jdk-headless via apt-get..." >&2
      DEBIAN_FRONTEND=noninteractive apt-get update -qq >&2 && DEBIAN_FRONTEND=noninteractive apt-get install -y -qq openjdk-11-jdk-headless >&2 || true
    elif command -v sudo >/dev/null 2>&1 && sudo -n true 2>/dev/null; then
      log "Installing openjdk-11-jdk-headless via sudo apt-get..." >&2
      sudo DEBIAN_FRONTEND=noninteractive apt-get update -qq >&2 && sudo DEBIAN_FRONTEND=noninteractive apt-get install -y -qq openjdk-11-jdk-headless >&2 || true
    fi
    for cand in /usr/lib/jvm/java-11-openjdk-amd64 /usr/lib/jvm/java-11-openjdk /usr/lib/jvm/default-java; do
      if [[ -f "${cand}/lib/server/libjvm.so" ]]; then
        echo "${cand}"
        return 0
      fi
    done
  fi
  # Zero-root portable fallback: download official Eclipse Temurin OpenJDK 11 (Linux x64) into ${VENV}/jdk-11
  if [[ "$(uname -s)" == "Linux" && "$(uname -m)" == "x86_64" ]]; then
    local portable_jdk="${VENV}/jdk-11"
    if [[ ! -f "${portable_jdk}/lib/server/libjvm.so" ]]; then
      log "Downloading portable OpenJDK 11 (Eclipse Temurin Linux x64) into ${portable_jdk}..." >&2
      mkdir -p -- "${portable_jdk}"
      curl -fsSL "https://api.adoptium.net/v3/binary/latest/11/ga/linux/x64/jdk/hotspot/normal/eclipse" \
        | tar -xz -C "${portable_jdk}" --strip-components=1
    fi
    if [[ -f "${portable_jdk}/lib/server/libjvm.so" ]]; then
      echo "${portable_jdk}"
      return 0
    fi
  fi
  return 1
}

link_jdk_into_venv() {
  local src_java="$1"
  if [[ "${src_java}" == "${VENV}" ]]; then
    return 0
  fi
  mkdir -p -- "${VENV}/lib/server"
  ln -sfn "${src_java}/lib/server/libjvm.so" "${VENV_JVM}"
  if [[ -x "${src_java}/bin/java" && ! -e "${VENV}/bin/java" ]]; then
    ln -sfn "${src_java}/bin/java" "${VENV}/bin/java"
  fi
}

check_tpu_env() {
  [[ -x "${PY}" && -f "${VENV_JVM}" ]] || return 1
  local real_jvm jdk_root
  real_jvm="$(readlink -f "${VENV_JVM}" 2>/dev/null || printf '%s' "${VENV_JVM}")"
  jdk_root="$(cd -- "$(dirname -- "${real_jvm}")/../.." && pwd -P)"
  JAVA_HOME="${jdk_root}" \
  JVM_PATH="${real_jvm}" \
  LD_LIBRARY_PATH="$(dirname -- "${real_jvm}"):${LD_LIBRARY_PATH:-}" \
  PYTHONNOUSERSITE=1 \
  PYTHONDONTWRITEBYTECODE=1 \
  "${PY}" -B -c '
from importlib.metadata import version
import vllm, tpu_inference, jax, torchax, torch, torchvision
import hydra, datasets, pandas, pyarrow, tensordict, math_verify
import evalplus, pebble, langdetect, nltk, syllapy, emoji, immutabledict
import textworld, gymnasium, jericho
import gym, selenium, onnxruntime, spacy, bs4, flask, thefuzz, cleantext, pyserini, jnius
import faiss, fastapi, uvicorn, requests
assert version("gym") == "0.24.0", version("gym")
assert version("pyserini") == "0.17.0", version("pyserini")
spacy.load("en_core_web_sm")
' >/dev/null 2>&1
}

if [[ "${MODE}" == "check" ]]; then
  if check_tpu_env; then
    log "OK: TPU environment at ${VENV} is healthy."
    exit 0
  else
    log "NOT READY: TPU environment at ${VENV} is missing or incomplete."
    exit 1
  fi
fi

if [[ "${MODE}" == "rebuild" && -d "${VENV}" ]]; then
  log "Removing existing ${VENV} for clean rebuild..."
  rm -rf -- "${VENV}"
fi

if check_tpu_env; then
  rm -f -- "${VENV}/lib/python3.12/site-packages/opd_vendored.pth"
  log "Reusing healthy TPU environment at ${VENV}"
  exit 0
fi

BASE_PY=""
for _py_cand in \
  "${MOPD_TPU_BASE_PY:-}" \
  /opt/maxtext_venv/bin/python3 \
  "$(command -v python3.12 || true)" \
  "$(command -v python3 || true)"; do
  if [[ -n "${_py_cand}" && -x "${_py_cand}" ]]; then
    if "${_py_cand}" -c 'import sys; raise SystemExit(0 if sys.version_info[:2] == (3, 12) else 1)' 2>/dev/null; then
      BASE_PY="${_py_cand}"
      break
    fi
  fi
done

if [[ -z "${BASE_PY}" ]]; then
  cat >&2 <<'EOF'
[setup_env_tpu] ERROR: Python 3.12 interpreter not found.
Install Python 3.12 (e.g. via apt / uv / Miniforge) or pass MOPD_TPU_BASE_PY=/path/to/python3.12.
EOF
  exit 1
fi

START_TS=$SECONDS
if [[ ! -x "${PY}" ]]; then
  "${BASE_PY}" -m venv --system-site-packages "${VENV}"
fi

JDK_HOME="$(resolve_or_install_jdk11 || true)"
if [[ -z "${JDK_HOME}" ]]; then
  cat >&2 <<'EOF'
[setup_env_tpu] ERROR: OpenJDK 11 (libjvm.so) not found and automatic install failed.
Install it with: sudo apt-get update && sudo apt-get install -y openjdk-11-jdk-headless
or set OPD_JAVA_HOME=/path/to/jdk-11.
EOF
  exit 1
fi
link_jdk_into_venv "${JDK_HOME}"
log "Building TPU Python 3.12 environment at ${VENV} using base=${BASE_PY} and jdk=${JDK_HOME}..."

# Preserve pre-installed hardware-matched jax/jaxlib/libtpu versions when inherited from base TPU image.
"${PY}" - "${CONSTRAINTS}" <<'PYPINS'
from importlib.metadata import PackageNotFoundError, version
import pathlib, sys
lines = [
    "torch==2.10.0",
    "torchvision==0.25.0",
    "transformers>=5.16.1,<5.21.0",
]
for pkg in ("jax", "jaxlib", "libtpu"):
    try:
        lines.append(f"{pkg}=={version(pkg)}")
    except PackageNotFoundError:
        pass
pathlib.Path(sys.argv[1]).write_text("\n".join(lines) + "\n")
PYPINS

export JAVA_HOME="${JDK_HOME}"
export CPATH="${JDK_HOME}/include:${JDK_HOME}/include/linux:${CPATH:-}"
export LDFLAGS="-L${JDK_HOME}/lib/server ${LDFLAGS:-}"
export LD_LIBRARY_PATH="${JDK_HOME}/lib/server:${LD_LIBRARY_PATH:-}"
export TMPDIR="/tmp/mopd-pip-tmp-$$"
mkdir -p -- "${TMPDIR}"

cleanup_tmp() {
  rm -rf -- "${TMPDIR}" "${CONSTRAINTS}" 2>/dev/null || true
}
trap cleanup_tmp EXIT

PIP_INSTALL=("${PY}" -m pip install --no-cache-dir --disable-pip-version-check -c "${CONSTRAINTS}" --quiet)

log "Step 1/6: Installing CPU torch==2.10.0..."
"${PIP_INSTALL[@]}" --index-url https://download.pytorch.org/whl/cpu torch==2.10.0

log "Step 2/6: Installing JAX TPU (if absent), tpu-inference==0.33.0, vllm-tpu==0.33.0 & torchax..."
if ! "${PY}" -c "import jax, jaxlib" >/dev/null 2>&1; then
  "${PIP_INSTALL[@]}" -f https://storage.googleapis.com/jax-releases/libtpu_releases.html "jax[tpu]"
fi
"${PIP_INSTALL[@]}" tpu-inference==0.33.0 vllm-tpu==0.33.0
if ! "${PY}" -c "import torchax" >/dev/null 2>&1; then
  "${PIP_INSTALL[@]}" torchax
fi

log "Step 3/6: Pinning CPU torchvision==0.25.0..."
"${PIP_INSTALL[@]}" --index-url https://download.pytorch.org/whl/cpu --force-reinstall --no-deps torchvision==0.25.0

log "Step 4/6: Installing 6-domain training, environment & 14-benchmark grading packages..."
"${PIP_INSTALL[@]}" \
  "ray[default]>=2.43.0" hydra-core omegaconf datasets pandas pyarrow accelerate codetiming dill \
  peft wandb pylatexenc jsonlines "huggingface_hub>=0.34.0" \
  math-verify==0.9.0 "tensordict>=0.8.0,<=0.10.0,!=0.9.0" \
  evalplus==0.3.1 pebble attrs langdetect nltk syllapy emoji absl-py immutabledict \
  "textworld[pddl]" alfworld==0.4.2 gymnasium networkx termcolor h5py jericho \
  gym==0.24.0 selenium onnxruntime pyjnius "spacy==3.8.14" beautifulsoup4 flask \
  thefuzz clean-text rank-bm25 scikit-learn rich faiss-cpu fastapi uvicorn requests tqdm google-cloud-storage

log "Step 5/6: Installing Java-11-compatible pyserini==0.17.0 & spaCy en_core_web_sm..."
"${PY}" -m pip install --no-cache-dir --disable-pip-version-check --no-deps --quiet pyserini==0.17.0
"${PY}" -m spacy download en_core_web_sm >/dev/null

rm -f -- "${VENV}/lib/python3.12/site-packages/opd_vendored.pth"

log "Step 6/6: Verifying complete TPU runtime..."
if ! check_tpu_env; then
  log "ERROR: Post-install verification failed for ${VENV}"
  exit 1
fi

log "TPU environment ready at ${VENV} in $((SECONDS - START_TS))s."
