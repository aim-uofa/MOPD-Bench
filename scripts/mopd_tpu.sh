#!/usr/bin/env bash
set -euo pipefail
code_root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd -P)"
export AGENTIC_OPD_CODE_ROOT="$code_root"
export AGENTIC_OPD_ROOT="${AGENTIC_OPD_ROOT:-$(dirname -- "$code_root")}"
export AGENTIC_OPD_ENV="${AGENTIC_OPD_ENV:-/tmp/mopd-tpu-venv}"
export CONDA_PREFIX="$AGENTIC_OPD_ENV"
export PATH="$AGENTIC_OPD_ENV/bin:$PATH"
export PYTHONPATH="$code_root:$code_root/agent_system/environments/env_package/alfworld"
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
export AGENTIC_OPD_OFFLINE=1 HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export HF_HOME="$AGENTIC_OPD_ROOT/cache/huggingface"
export HUMANEVAL_OVERRIDE_PATH="$AGENTIC_OPD_ROOT/data/evalplus/HumanEvalPlus-v0.1.10.jsonl"
export MBPP_OVERRIDE_PATH="$AGENTIC_OPD_ROOT/data/evalplus/MbppPlus-v0.2.0.jsonl"
export ALFWORLD_DATA="$AGENTIC_OPD_ROOT/data/alfworld" NLTK_DATA="$AGENTIC_OPD_ROOT/data/nltk"
export OPD_REQUIRE_TPU=1
export VLLM_ENABLE_V1_MULTIPROCESSING="${VLLM_ENABLE_V1_MULTIPROCESSING:-0}"
export VLLM_RPC_BASE_PATH="${VLLM_RPC_BASE_PATH:-/tmp/mopd-vllm}"
export TMPDIR="${TMPDIR:-/tmp/mopd-tmp}"
export RAY_TMPDIR="${OPD_RAY_TMPDIR:-/tmp/mopd-ray}"
# Automatically place large non-executable caches & staging files on a dedicated RAM disk
# (>= 32 GiB free): prefers /tmp/tpu_logs when mounted as tmpfs (e.g. GKE / Kubernetes TPU pods
# with small 50 GiB container rootfs), then /dev/shm, then /tmp.
# Keep TMPDIR and AGENTIC_OPD_ENV on /tmp because /dev/shm may be mounted noexec.
_tpu_logs_tmpfs_kb="$(df -PT /tmp/tpu_logs 2>/dev/null | awk 'NR==2 && $2=="tmpfs" {print $5}' || echo 0)"
_shm_avail_kb="$(df -Pk /dev/shm 2>/dev/null | awk 'NR==2 {print $4}' || echo 0)"
if [[ "${_tpu_logs_tmpfs_kb:-0}" =~ ^[0-9]+$ ]] && (( _tpu_logs_tmpfs_kb >= 33554432 )); then
    _fast_local_base="/tmp/tpu_logs"
elif [[ "${_shm_avail_kb:-0}" =~ ^[0-9]+$ ]] && (( _shm_avail_kb >= 33554432 )); then
    _fast_local_base="/dev/shm"
else
    _fast_local_base="/tmp"
fi
export OPD_STAGE_DIR="${OPD_STAGE_DIR:-$_fast_local_base/mopd-stage}"
export JAX_COMPILATION_CACHE_DIR="${JAX_COMPILATION_CACHE_DIR:-$_fast_local_base/mopd-jax-cache}"
export JAX_ENABLE_COMPILATION_CACHE="${JAX_ENABLE_COMPILATION_CACHE:-false}"
export JAX_PERSISTENT_CACHE_MIN_COMPILE_TIME_SECS="${JAX_PERSISTENT_CACHE_MIN_COMPILE_TIME_SECS:-99999999}"
export OPD_PYCACHE_DIR="${OPD_PYCACHE_DIR:-$_fast_local_base/mopd-pycache-$UID}"
export PYTHONPYCACHEPREFIX="$OPD_PYCACHE_DIR"
export OPD_JAVA_PREFS_DIR="${OPD_JAVA_PREFS_DIR:-$_fast_local_base/mopd-java-prefs-$UID}"
export OPD_MATH_WORKERS="${OPD_MATH_WORKERS:-4}"
export OPD_DISABLE_PREFIX_CACHE="${OPD_DISABLE_PREFIX_CACHE:-1}"
export AGENTIC_OPD_RETRIEVER_THREADS="${AGENTIC_OPD_RETRIEVER_THREADS:-64}"
export OPD_MAX_COMPILED_BUCKETS="${OPD_MAX_COMPILED_BUCKETS:-16}"
export OPD_MAX_CPU_TEACHERS="${OPD_MAX_CPU_TEACHERS:-8}"
export MOPD_TPU_GLOO_TIMEOUT="${MOPD_TPU_GLOO_TIMEOUT:-3600}"
case "${1:-}" in
    train|eval|eval-batch) export JE_ARROW_MALLOC_CONF="${JE_ARROW_MALLOC_CONF:-background_thread:false}" ;;
esac
ulimit -c 0 || true
mkdir -p -- "$TMPDIR" "$OPD_STAGE_DIR" "$VLLM_RPC_BASE_PATH" "$RAY_TMPDIR" "$JAX_COMPILATION_CACHE_DIR" "$OPD_PYCACHE_DIR" "$OPD_JAVA_PREFS_DIR"
cd "$code_root"

# Auto-discover multi-host Cloud TPU VM workers from GCE Metadata Server when
# TPU_WORKER_HOSTNAMES / MOPD_PAIR_HOSTNAMES are not pre-populated by the job launcher.
if [[ -z "${MOPD_PAIR_HOSTNAMES:-${TPU_WORKER_HOSTNAMES:-}}" && "${MOPD_TPU_SINGLE_HOST:-0}" != "1" ]]; then
    _gce_endpoints="$(curl -fsSL --connect-timeout 0.5 --max-time 1.5 -H 'Metadata-Flavor: Google' \
        'http://metadata.google.internal/computeMetadata/v1/instance/attributes/worker-network-endpoints' 2>/dev/null || true)"
    if [[ -n "${_gce_endpoints}" ]]; then
        TPU_WORKER_HOSTNAMES="$(printf '%s' "${_gce_endpoints}" | tr ',' '\n' | awk -F: 'NF>=3 && $3!="" {print $3}' | paste -sd, -)"
        export TPU_WORKER_HOSTNAMES
    fi
    if [[ -z "${CLOUD_TPU_TASK_ID:-}" ]]; then
        _gce_wid="$(curl -fsSL --connect-timeout 0.5 --max-time 1.5 -H 'Metadata-Flavor: Google' \
            'http://metadata.google.internal/computeMetadata/v1/instance/attributes/agent-worker-number' 2>/dev/null || true)"
        if [[ "${_gce_wid}" =~ ^[0-9]+$ ]]; then
            export CLOUD_TPU_TASK_ID="${_gce_wid}"
        fi
    fi
fi

# Dry-run or non-train commands run directly without starting a multi-host Ray cluster.
if [[ "${1:-}" != "train" ]] || [[ " $* " == *" --dry-run "* ]]; then
    exec "$AGENTIC_OPD_ENV/bin/python" -B -m opd.launch "$@"
fi

# Multi-host 8-chip TPU training orchestration:
# Form a Ray cluster across all TPU hosts over pure TCP (zero shared-FS race),
# run the MOPD driver on the head host, and tear down workers when the head closes.
IFS=',' read -r -a TPU_HOSTS <<<"${MOPD_PAIR_HOSTNAMES:-${TPU_WORKER_HOSTNAMES:-}}"
NUM_HOSTS="${#TPU_HOSTS[@]}"
if [[ "$NUM_HOSTS" -le 1 ]] || [[ "${MOPD_TPU_SINGLE_HOST:-0}" == "1" ]]; then
    export MOPD_TPU_NUM_HOSTS=1
    exec "$AGENTIC_OPD_ENV/bin/python" -B -m opd.launch "$@"
fi

RAY_PORT="${MOPD_TPU_RAY_PORT:-6387}"
HEAD_HOST="${TPU_HOSTS[0]}"
read -r HEAD_IP MY_IP IS_HEAD <<<"$("$AGENTIC_OPD_ENV/bin/python" - "$HEAD_HOST" <<'PY'
import socket, subprocess, sys, time
head_host = sys.argv[1]
deadline = time.monotonic() + 120.0
head_ip = None
while time.monotonic() < deadline:
    try:
        head_ip = socket.gethostbyname(head_host)
        break
    except OSError:
        time.sleep(1.0)
if not head_ip:
    raise RuntimeError(f"Cannot resolve TPU head host {head_host!r} within 120s")
local_ips = subprocess.check_output(["hostname", "-I"], text=True).split()
is_head = (head_ip in local_ips) or (head_host == socket.gethostname())
my_ip = head_ip if (head_ip in local_ips) else (local_ips[0] if local_ips else "127.0.0.1")
print(f"{head_ip} {my_ip} {1 if is_head else 0}")
PY
)"
RAY_CPUS="${MOPD_TPU_RAY_CPUS:-40}"
NODE_RAY_TMP="/tmp/mopd-ray-node-$$"
mkdir -p -- "$NODE_RAY_TMP"

export RAY_EXPERIMENTAL_NOSET_TPU_VISIBLE_CHIPS=1
export RAY_EXPERIMENTAL_NOSET_CUDA_VISIBLE_DEVICES=1
export RAY_AUTH_MODE=token
export RAY_AUTH_TOKEN="${MOPD_TPU_RAY_TOKEN:-$(printf 'mopd-tpu|%s|%s' "${MOPD_PAIR_HOSTNAMES:-${TPU_WORKER_HOSTNAMES:-}}" "$*" | sha256sum | cut -c1-32)}"

"$AGENTIC_OPD_ENV/bin/ray" stop --force >/dev/null 2>&1 || true

if [[ "$IS_HEAD" == "1" ]]; then
    "$AGENTIC_OPD_ENV/bin/ray" start --head \
        --node-ip-address="$HEAD_IP" \
        --port="$RAY_PORT" \
        --min-worker-port=20000 \
        --max-worker-port=28999 \
        --num-cpus="$RAY_CPUS" \
        --num-gpus=0 \
        --resources='{"TPU_HOST": 1}' \
        --object-store-memory=2147483648 \
        --include-dashboard=false \
        --disable-usage-stats \
        --temp-dir="$NODE_RAY_TMP"

    cleanup_head() {
        local rc=$?
        "$AGENTIC_OPD_ENV/bin/ray" stop --force >/dev/null 2>&1 || true
        rm -rf -- "$NODE_RAY_TMP" || true
        exit "$rc"
    }
    trap cleanup_head EXIT

    # Wait until all TPU hosts have joined the Ray cluster.
    "$AGENTIC_OPD_ENV/bin/python" -B - "$HEAD_IP:$RAY_PORT" "$NUM_HOSTS" <<'PY'
import sys, time
import ray
addr, expected = sys.argv[1], int(sys.argv[2])
ray.init(address=addr, logging_level="ERROR")
t0 = time.time()
while time.time() - t0 < 900:
    total = ray.cluster_resources().get("TPU_HOST", 0.0)
    if int(round(total)) >= expected:
        print(f"[mopd_tpu] Ray cluster ready: {int(round(total))}/{expected} TPU hosts online.", flush=True)
        ray.shutdown()
        sys.exit(0)
    time.sleep(1)
raise TimeoutError(f"Timed out waiting for {expected} TPU_HOST nodes in Ray cluster")
PY

    export MOPD_TPU_RAY_ADDRESS="$HEAD_IP:$RAY_PORT"
    export MOPD_TPU_NUM_HOSTS="$NUM_HOSTS"
    "$AGENTIC_OPD_ENV/bin/python" -B -m opd.launch "$@"
else
    # Wait over pure TCP for Head host's Ray GCS port to accept connections.
    "$AGENTIC_OPD_ENV/bin/python" -B - "$HEAD_IP" "$RAY_PORT" <<'PY'
import socket, sys, time
host, port = sys.argv[1], int(sys.argv[2])
t0 = time.time()
while time.time() - t0 < 900:
    try:
        with socket.create_connection((host, port), timeout=2):
            sys.exit(0)
    except OSError:
        time.sleep(1)
raise TimeoutError(f"Timed out waiting for Ray head at {host}:{port}")
PY

    "$AGENTIC_OPD_ENV/bin/ray" start \
        --address="$HEAD_IP:$RAY_PORT" \
        --node-ip-address="$MY_IP" \
        --min-worker-port=20000 \
        --max-worker-port=28999 \
        --num-cpus="$RAY_CPUS" \
        --num-gpus=0 \
        --resources='{"TPU_HOST": 1}' \
        --object-store-memory=2147483648 \
        --disable-usage-stats \
        --temp-dir="$NODE_RAY_TMP"

    echo "[mopd_tpu] Worker host ($MY_IP) joined Ray head $HEAD_IP:$RAY_PORT; monitoring head..."
    "$AGENTIC_OPD_ENV/bin/python" -B - "$HEAD_IP" "$RAY_PORT" <<'PY'
import socket, sys, time
host, port = sys.argv[1], int(sys.argv[2])
fails = 0
while fails < 3:
    try:
        with socket.create_connection((host, port), timeout=2):
            fails = 0
    except OSError:
        fails += 1
    time.sleep(2)
PY

    "$AGENTIC_OPD_ENV/bin/ray" stop --force >/dev/null 2>&1 || true
    rm -rf -- "$NODE_RAY_TMP" || true
    echo "[mopd_tpu] Worker host ($MY_IP) exiting cleanly after Ray head shutdown."
    exit 0
fi
