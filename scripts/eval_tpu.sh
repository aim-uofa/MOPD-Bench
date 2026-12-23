#!/usr/bin/env bash
# One-click TPU evaluation launcher for trained checkpoints, official pretrained base models,
# and released domain GRPO teacher models.
# Default evaluation setting:
#   - Competition math (aime24, aime25, hmmt25): 32 seeds (mean & sample std)
#   - All other selected benchmarks: 4 seeds (mean & sample std)
#   - Benchmarks selectable via --benchmarks (default: all 14 benchmarks)
# Symmetric CLI with scripts/eval_gpu.sh.
#
# Works identically on:
#   - Single-host TPUs (v4-8 / v5e-8 / v6e-8 / v5p-8): runs & grades directly into results_eval/<RUN_NAME>/.
#   - Multi-host TPUs (v4-16 / v5p-16 / v7x): shards across hosts, synchronizes TPU teardown,
#     and automatically merges & grades all shards on Host 0 into results_eval/<RUN_NAME>/.
#
# Examples:
#   # 1) Evaluate a trained checkpoint:
#   bash scripts/eval_tpu.sh \
#     --model /path/to/checkpoints/mopd_tpu_2b_vanilla/global_step_300 \
#     --benchmarks all --run-name eval_tpu_2b_vanilla_step300
#
#   # 2) Evaluate an official pretrained base model:
#   bash scripts/eval_tpu.sh --pretrained --size 2b --benchmarks all --run-name eval_tpu_pretrained_2b
#
#   # 3) Evaluate a single domain teacher (or '--teacher all' for all 6 teachers):
#   bash scripts/eval_tpu.sh --teacher math --size 2b --benchmarks all --run-name eval_tpu_teacher_2b_math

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
MEM_UTIL="0.85"
SHARD_WORLD_OV=""
SHARD_INDEX_OV=""
EXTRA_ARGS=()

usage() {
  cat <<'EOF'
Usage:
  bash scripts/eval_tpu.sh --model PATH [options]
  bash scripts/eval_tpu.sh --pretrained [--size 2b|4b|9b] [options]
  bash scripts/eval_tpu.sh --teacher DOMAIN|CSV|all [--size 2b|4b|9b] [options]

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
  --gpu-memory-utilization F vLLM TPU HBM utilization fraction (default: 0.85)
  --run-name NAME            Output folder under results_eval/<NAME> (used as prefix when --teacher has multiple domains)
  --shard-world W            Override number of TPU hosts (auto-detected from TPU_WORKER_HOSTNAMES / GCE metadata)
  --shard-index R            Override 0-based TPU host index (auto-detected)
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
    --gpu-memory-utilization) MEM_UTIL="$2"; shift 2 ;;
    --run-name|--run_name) RUN_NAME="$2"; shift 2 ;;
    --shard-world) SHARD_WORLD_OV="$2"; shift 2 ;;
    --shard-index) SHARD_INDEX_OV="$2"; shift 2 ;;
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
  echo "[eval_tpu] ERROR: Specify exactly one of --model (or --checkpoint), --pretrained, or --teacher." >&2
  usage >&2
  exit 2
fi

case "${SIZE}" in
  2b) SIZE_TAG="2B" ;;
  4b) SIZE_TAG="4B" ;;
  9b) SIZE_TAG="9B" ;;
  *) echo "[eval_tpu] ERROR: Unsupported --size '${SIZE}' (expected 2b, 4b, or 9b)." >&2; exit 2 ;;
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
    *) echo "[eval_tpu] ERROR: Unknown teacher domain '$1' (expected math, code, instruction_following, alfworld, webshop, searchqa, or all)." >&2; exit 2 ;;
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
    echo "[eval_tpu] ERROR: Empty --teacher list." >&2
    exit 2
  fi
  if [[ "${#CLEAN_TEACHERS[@]}" -gt 1 ]]; then
    for td in "${CLEAN_TEACHERS[@]}"; do
      resolved_pair="$(resolve_teacher_model_path "${td}")"
      dom_slug="${resolved_pair%%|*}"
      dom_model="${resolved_pair##*|}"
      if [[ -n "${RUN_NAME}" ]]; then
        sub_run="${RUN_NAME}_${dom_slug}"
      else
        sub_run="eval_teacher_qwen3.5-${SIZE}_${dom_slug}"
      fi
      FORWARD_ARGS=(
        --model "${dom_model}"
        --benchmarks "${BENCHMARKS}"
        --gpu-memory-utilization "${MEM_UTIL}"
        --run-name "${sub_run}"
        --project-root "${PROJECT_ROOT}"
      )
      if [[ -n "${SEEDS}" ]]; then
        FORWARD_ARGS+=(--seeds "${SEEDS}")
      else
        FORWARD_ARGS+=(--num-seeds "${NUM_SEEDS}" --comp-math-seeds "${COMP_MATH_SEEDS}")
      fi
      [[ -n "${BATCH_SIZE}" ]] && FORWARD_ARGS+=(--batch-size "${BATCH_SIZE}")
      [[ -n "${SHARD_WORLD_OV}" ]] && FORWARD_ARGS+=(--shard-world "${SHARD_WORLD_OV}")
      [[ -n "${SHARD_INDEX_OV}" ]] && FORWARD_ARGS+=(--shard-index "${SHARD_INDEX_OV}")
      echo "[eval_tpu] Evaluating ${SIZE_TAG} ${dom_slug} teacher -> results_eval/${sub_run}"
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

export AGENTIC_OPD_ENV="${AGENTIC_OPD_ENV:-/tmp/mopd-tpu-venv}"
if [[ ! -x "${AGENTIC_OPD_ENV}/bin/python" ]]; then
  bash "${CODE_ROOT}/scripts/setup_env_tpu.sh"
fi

# Auto-detect multi-host Cloud TPU topology when not explicitly specified.
if [[ -z "${MOPD_PAIR_HOSTNAMES:-${TPU_WORKER_HOSTNAMES:-}}" && "${MOPD_TPU_SINGLE_HOST:-0}" != "1" ]]; then
  _gce_ep="$(curl -fsSL --connect-timeout 0.5 --max-time 1.5 -H 'Metadata-Flavor: Google' \
    'http://metadata.google.internal/computeMetadata/v1/instance/attributes/worker-network-endpoints' 2>/dev/null || true)"
  if [[ -n "${_gce_ep}" ]]; then
    export TPU_WORKER_HOSTNAMES="$(printf '%s' "${_gce_ep}" | tr ',' '\n' | awk -F: 'NF>=3 && $3!="" {print $3}' | paste -sd, -)"
  fi
  if [[ -z "${CLOUD_TPU_TASK_ID:-}" ]]; then
    _gce_id="$(curl -fsSL --connect-timeout 0.5 --max-time 1.5 -H 'Metadata-Flavor: Google' \
      'http://metadata.google.internal/computeMetadata/v1/instance/attributes/agent-worker-number' 2>/dev/null || true)"
    [[ "${_gce_id}" =~ ^[0-9]+$ ]] && export CLOUD_TPU_TASK_ID="${_gce_id}"
  fi
fi

IFS=',' read -r -a _HOSTS <<<"${MOPD_PAIR_HOSTNAMES:-${TPU_WORKER_HOSTNAMES:-}}"
AUTO_WORLD="${#_HOSTS[@]}"
(( AUTO_WORLD < 1 )) && AUTO_WORLD=1
[[ "${MOPD_TPU_SINGLE_HOST:-0}" == "1" ]] && AUTO_WORLD=1

SHARD_WORLD="${SHARD_WORLD_OV:-${SHARD_WORLD:-${MAILBOX_WORLD_SIZE:-${AUTO_WORLD}}}}"
if [[ -n "${SHARD_INDEX_OV}" ]]; then
  SHARD_INDEX="${SHARD_INDEX_OV}"
elif [[ -n "${SHARD_INDEX:-}" ]]; then
  SHARD_INDEX="${SHARD_INDEX}"
elif [[ -n "${JOB_COMPLETION_INDEX:-}" ]]; then
  SHARD_INDEX="${JOB_COMPLETION_INDEX}"
elif [[ -n "${CLOUD_TPU_TASK_ID:-}" ]]; then
  SHARD_INDEX="${CLOUD_TPU_TASK_ID}"
elif (( SHARD_WORLD > 1 && ${#_HOSTS[@]} == SHARD_WORLD )); then
  SHARD_INDEX="$("${AGENTIC_OPD_ENV}/bin/python" - "${MOPD_PAIR_HOSTNAMES:-${TPU_WORKER_HOSTNAMES}}" <<'PYIDX'
import socket, subprocess, sys, time
hosts = [h.strip() for h in sys.argv[1].split(",") if h.strip()]
my_ips = set(subprocess.check_output(["hostname", "-I"], text=True).split())
my_name = socket.gethostname()
deadline = time.monotonic() + 120.0
while time.monotonic() < deadline:
    for idx, h in enumerate(hosts):
        if h == my_name:
            print(idx)
            raise SystemExit(0)
        try:
            if socket.gethostbyname(h) in my_ips:
                print(idx)
                raise SystemExit(0)
        except OSError:
            pass
    time.sleep(1.0)
raise SystemExit("Cannot match local host in TPU_WORKER_HOSTNAMES=" + sys.argv[1])
PYIDX
)"
else
  SHARD_INDEX=0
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
  if (( SHARD_WORLD > 1 )); then
    RUN_NAME="eval_${_m_base}"
  else
    RUN_NAME="eval_${_m_base}_$(date '+%Y%m%d_%H%M%S')"
  fi
fi

# Resolve HF export path and stage locally on fast RAM disk if mounted over FUSE so vLLM loads at RAM speed.
RESOLVED_MODEL="$("${AGENTIC_OPD_ENV}/bin/python" -c '
import sys
sys.path.insert(0, sys.argv[1])
from opd.models import resolve_model
print(resolve_model(sys.argv[2], require=True))
' "${CODE_ROOT}" "${MODEL}")"
export OPD_CANONICAL_MODEL="${RESOLVED_MODEL}"

STAGED_DIR=""
cleanup_stage() {
  if [[ -n "${STAGED_DIR}" && -d "${STAGED_DIR}" ]]; then
    rm -rf -- "${STAGED_DIR}" 2>/dev/null || true
  fi
}
trap cleanup_stage EXIT

_tpu_logs_tmpfs_kb="$(df -PT /tmp/tpu_logs 2>/dev/null | awk 'NR==2 && $2=="tmpfs" {print $5}' || echo 0)"
_shm_kb="$(df -Pk /dev/shm 2>/dev/null | awk 'NR==2 {print $4}' || echo 0)"
if [[ "${_tpu_logs_tmpfs_kb:-0}" =~ ^[0-9]+$ ]] && (( _tpu_logs_tmpfs_kb >= 33554432 )); then
  _stage_base="/tmp/tpu_logs"
elif [[ "${_shm_kb:-0}" =~ ^[0-9]+$ ]] && (( _shm_kb >= 33554432 )); then
  _stage_base="/dev/shm"
else
  _stage_base="/tmp"
fi

MODEL_FOR_EVAL="$("${AGENTIC_OPD_ENV}/bin/python" - "${CODE_ROOT}" "${RESOLVED_MODEL}" "${_stage_base}/mopd-eval-stage-$$" <<'PYSTAGE'
import sys
from pathlib import Path
sys.path.insert(0, sys.argv[1])
from opd.training.tpu_worker import _gcs_location, _stage_checkpoint_from_gcs
src, dst = sys.argv[2], Path(sys.argv[3])
if _gcs_location(Path(src)) is not None:
    print(_stage_checkpoint_from_gcs(src, dst))
else:
    print(src)
PYSTAGE
)"
if [[ "${MODEL_FOR_EVAL}" != "${RESOLVED_MODEL}" ]]; then
  STAGED_DIR="${MODEL_FOR_EVAL}"
fi

if (( SHARD_WORLD <= 1 )); then
  SINGLE_RC=0
  bash "${CODE_ROOT}/scripts/mopd_tpu.sh" eval \
    --project-root "${PROJECT_ROOT}" \
    --model "${MODEL_FOR_EVAL}" \
    --benchmarks "${BENCHMARKS}" \
    --gpu-memory-utilization "${MEM_UTIL}" \
    --run-name "${RUN_NAME}" \
    "${SEED_ARGS[@]}" \
    "${BATCH_ARGS[@]}" \
    ${EXTRA_ARGS[@]+"${EXTRA_ARGS[@]}"} || SINGLE_RC=$?
  exit "${SINGLE_RC}"
fi

# Multi-host TPU evaluation: shard generation across all hosts, then merge & grade on Host 0.
SUITE_REL="${RUN_NAME}_shards"
SYNC_DIR="${PROJECT_ROOT}/results_eval/${SUITE_REL}/sync"
MERGED_OUT="${PROJECT_ROOT}/results_eval/${RUN_NAME}"

if [[ -e "${MERGED_OUT}" ]]; then
  echo "[eval_tpu] ERROR: Output directory already exists: ${MERGED_OUT}" >&2
  exit 1
fi

EVAL_RC=0
bash "${CODE_ROOT}/scripts/mopd_tpu.sh" eval \
  --project-root "${PROJECT_ROOT}" \
  --model "${MODEL_FOR_EVAL}" \
  --benchmarks "${BENCHMARKS}" \
  --gpu-memory-utilization "${MEM_UTIL}" \
  --shard-world "${SHARD_WORLD}" \
  --shard-index "${SHARD_INDEX}" \
  --skip-grading \
  --sync-dir "${SYNC_DIR}" \
  --run-name "${SUITE_REL}/host-${SHARD_INDEX}" \
  "${SEED_ARGS[@]}" \
  "${BATCH_ARGS[@]}" \
  ${EXTRA_ARGS[@]+"${EXTRA_ARGS[@]}"} || EVAL_RC=$?

cleanup_stage
STAGED_DIR=""

write_sync_json() {
  local target="$1" rc_val="$2" tmp
  mkdir -p -- "$(dirname -- "${target}")"
  tmp="${target}.tmp.$$.${RANDOM}"
  printf '{"rc": %d}\n' "${rc_val}" > "${tmp}"
  mv -f -- "${tmp}" "${target}"
}

write_sync_json "${SYNC_DIR}/shard_${SHARD_INDEX}.closed" "${EVAL_RC}"
if [[ "${EVAL_RC}" -ne 0 ]]; then
  if [[ "${SHARD_INDEX}" -eq 0 ]]; then
    write_sync_json "${SYNC_DIR}/merge_done.json" "${EVAL_RC}"
  fi
  exit "${EVAL_RC}"
fi

if [[ "${SHARD_INDEX}" -eq 0 ]]; then
  CLOSE_RC=0
  "${AGENTIC_OPD_ENV}/bin/python" - "${SYNC_DIR}" "${SHARD_WORLD}" "${OPD_TPU_SYNC_TIMEOUT:-3600}" <<'PYCLOSED' || CLOSE_RC=$?
import json, os, sys, time
from pathlib import Path

def read_rc(path):
    try:
        raw = path.read_text(encoding="utf-8").strip()
        if not raw:
            return None
        data = json.loads(raw)
        return int(data["rc"]) if isinstance(data, dict) and "rc" in data else None
    except (OSError, ValueError, TypeError):
        return None

sync_dir, world, timeout_s = Path(sys.argv[1]), int(sys.argv[2]), float(sys.argv[3])
deadline = time.monotonic() + timeout_s
while time.monotonic() < deadline:
    try:
        os.listdir(sync_dir)
    except OSError:
        pass
    ready = 0
    for r in range(world):
        if (sync_dir / f"rank_{r}.failed").is_file():
            raise SystemExit(1)
        marker = sync_dir / f"shard_{r}.closed"
        if marker.is_file():
            rc = read_rc(marker)
            if rc is None:
                continue
            if rc != 0:
                raise SystemExit(rc)
            ready += 1
    if ready == world:
        raise SystemExit(0)
    time.sleep(2.0)
raise TimeoutError(f"Timed out waiting for all {world} TPU shards to close in {sync_dir}")
PYCLOSED
  if [[ "${CLOSE_RC}" -ne 0 ]]; then
    write_sync_json "${SYNC_DIR}/merge_done.json" "${CLOSE_RC}"
    exit "${CLOSE_RC}"
  fi

  SHARD_DIRS=()
  for ((r = 0; r < SHARD_WORLD; r++)); do
    SHARD_DIRS+=("${PROJECT_ROOT}/results_eval/${SUITE_REL}/host-${r}")
  done
  echo "[eval_tpu] Merging and grading ${SHARD_WORLD} shards into ${MERGED_OUT}..."
  MERGE_RC=0
  OPD_MATH_WORKERS="${OPD_MATH_WORKERS:-32}" \
  OPD_EVALPLUS_WORKERS="${OPD_EVALPLUS_WORKERS:-64}" \
  OPD_LCB_WORKERS="${OPD_LCB_WORKERS:-64}" \
  bash "${CODE_ROOT}/scripts/mopd_tpu.sh" merge-eval \
    --project-root "${PROJECT_ROOT}" \
    --shards "${SHARD_DIRS[@]}" \
    --output-dir "${MERGED_OUT}" || MERGE_RC=$?
  write_sync_json "${SYNC_DIR}/merge_done.json" "${MERGE_RC}"
  if [[ "${MERGE_RC}" -ne 0 ]]; then
    exit "${MERGE_RC}"
  fi
  echo "[eval_tpu] Complete! Final report: ${MERGED_OUT}/table.csv"
else
  "${AGENTIC_OPD_ENV}/bin/python" - "${SYNC_DIR}" "${SHARD_WORLD}" "${OPD_TPU_SYNC_TIMEOUT:-3600}" <<'PYWAIT'
import json, os, sys, time
from pathlib import Path

def read_rc(path):
    try:
        raw = path.read_text(encoding="utf-8").strip()
        if not raw:
            return None
        data = json.loads(raw)
        return int(data["rc"]) if isinstance(data, dict) and "rc" in data else None
    except (OSError, ValueError, TypeError):
        return None

sync_dir, world, timeout_s = Path(sys.argv[1]), int(sys.argv[2]), float(sys.argv[3])
marker = sync_dir / "merge_done.json"
deadline = time.monotonic() + timeout_s
while time.monotonic() < deadline:
    try:
        os.listdir(sync_dir)
    except OSError:
        pass
    if marker.is_file():
        rc = read_rc(marker)
        if rc is not None:
            raise SystemExit(rc)
    for r in range(world):
        if (sync_dir / f"rank_{r}.failed").is_file():
            raise SystemExit(1)
        closed = sync_dir / f"shard_{r}.closed"
        if closed.is_file():
            rc = read_rc(closed)
            if rc is not None and rc != 0:
                raise SystemExit(rc)
    time.sleep(2.0)
raise TimeoutError(f"Timed out waiting for Host 0 merge completion marker {marker}")
PYWAIT
fi
