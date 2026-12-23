"""Use workspace assets and local compiler/temp/socket paths without replacing HOME."""

import os
from pathlib import Path
import sys
import tempfile
import time
import uuid


CODE_ROOT = Path(__file__).resolve().parents[1]
PROJECT_ROOT = Path(os.environ.get("AGENTIC_OPD_ROOT") or CODE_ROOT.parent).resolve()

# Keep these destinations consistent with bootstrap/paths.sh. Libraries such as
# TileLang and FlashInfer do not honor XDG_CACHE_HOME for their compiler caches.
PATH_ENVIRONMENT = {
    "CUDA_HOME": "conda-envs/cuda-toolkit", "CUDA_PATH": "conda-envs/cuda-toolkit",
    "TMPDIR": "tmp", "TMP": "tmp", "TEMP": "tmp",
    "PYTHONPYCACHEPREFIX": "cache/pycache",
    "XDG_CACHE_HOME": "cache/xdg", "XDG_CONFIG_HOME": "cache/config",
    "XDG_DATA_HOME": "cache/xdg-data", "XDG_STATE_HOME": "cache/xdg-state",
    "PIP_CACHE_DIR": "cache/pip", "CONDA_PKGS_DIRS": "cache/conda-pkgs",
    "HF_HOME": "cache/huggingface", "HF_HUB_CACHE": "cache/huggingface/hub",
    "HUGGINGFACE_HUB_CACHE": "cache/huggingface/hub",
    "HF_DATASETS_CACHE": "cache/huggingface/datasets",
    "HF_ASSETS_CACHE": "cache/huggingface/assets", "HF_XET_CACHE": "cache/huggingface/xet",
    "TORCH_HOME": "cache/torch", "TORCH_EXTENSIONS_DIR": "cache/torch-extensions",
    "TILELANG_CACHE_DIR": "cache/tilelang", "TILELANG_TMP_DIR": "tmp/tilelang",
    # FlashInfer appends .cache/flashinfer/<version>/<arch> to this base.
    "FLASHINFER_WORKSPACE_BASE": "cache/flashinfer-workspace",
    "FLASHINFER_CUBIN_DIR": "cache/flashinfer-cubins",
    "CUTE_DSL_CACHE_DIR": "cache/cutlass", "TVM_FFI_CACHE_DIR": "cache/tvm-ffi",
    "TEST_DATA_ROOT_PATH": "cache/tvm-test-data",
    "CUDA_CACHE_PATH": "cache/cuda", "VLLM_CACHE_ROOT": "cache/vllm",
    "VLLM_CONFIG_ROOT": "cache/vllm-config", "NUMBA_CACHE_DIR": "cache/numba",
    "MPLCONFIGDIR": "cache/matplotlib", "WANDB_DIR": "logs/wandb",
    "WANDB_CACHE_DIR": "cache/wandb", "WANDB_CONFIG_DIR": "cache/wandb-config",
    "ALFWORLD_DATA": "data/alfworld", "NLTK_DATA": "data/nltk",
}

_CONTROL_ENVIRONMENT = {
    "PYTHONDONTWRITEBYTECODE": "1", "PYTHONNOUSERSITE": "1",
    "TOKENIZERS_PARALLELISM": "false", "WANDB_MODE": "disabled",
    "NCCL_CUMEM_ENABLE": "0", "RAY_USAGE_STATS_ENABLED": "0",
    # Filter only the repeating capacity advisory forwarded to the driver.
    # Ray's 95% disk guard and the original raylet log files stay unchanged.
    "RAY_DEDUP_LOGS": "1",
    "RAY_DEDUP_LOGS_SKIP_REGEX": (
        r"file_system_monitor\.cc:\d+: .* is over \d+(?:\.\d+)?% full, available space: "
        r".* Object creation will fail if spilling is required\."
    ),
    "VLLM_USAGE_STATS_ENABLED": "0", "PYTHONUNBUFFERED": "1",
    "HF_HUB_DISABLE_TELEMETRY": "1", "PIP_DISABLE_PIP_VERSION_CHECK": "1",
    "HYDRA_FULL_ERROR": "1", "DO_NOT_TRACK": "1",
    "HF_HUB_OFFLINE": "1", "HF_DATASETS_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1",
    "AGENTIC_OPD_OFFLINE": "1",
    "ORT_DISABLE_ALL_TELEMETRY": "1",
    "VLLM_HOST_IP": "127.0.0.1",
}

FILE_ENVIRONMENT = {
    "HUMANEVAL_OVERRIDE_PATH": "data/evalplus/HumanEvalPlus-v0.1.10.jsonl",
    "MBPP_OVERRIDE_PATH": "data/evalplus/MbppPlus-v0.2.0.jsonl",
}


def ray_temp_dir():
    """Keep Ray's Unix sockets short even when the workspace path is long."""
    # Match bootstrap/paths.sh. Keep Ray independent of general temporary files.
    path = Path(os.environ.get("OPD_RAY_TMPDIR") or "/tmp/mopd-ray")
    if not path.is_absolute():
        raise ValueError("OPD_RAY_TMPDIR must be a short absolute path, e.g. /tmp/mopd-ray-custom")
    # Do not resolve symlinks: a short alias may point at a long physical path.
    return str(path)


_RAY_JOB_DIRECTORIES = {}


def ray_job_temp_dir():
    """A short private Ray root per driver, including concurrently launched jobs."""
    key = (os.getpid(), ray_temp_dir())
    if key not in _RAY_JOB_DIRECTORIES:
        _RAY_JOB_DIRECTORIES[key] = str(Path(key[1]) / uuid.uuid4().hex[:8])
    return _RAY_JOB_DIRECTORIES[key]


def configure_paths(root=PROJECT_ROOT):
    root = Path(root).resolve()
    runtime_tmp = Path("/tmp/mopd-tmp")
    for key, suffix in PATH_ENVIRONMENT.items():
        # Setting a destination must not eagerly create unused caches, config
        # trees, or empty stand-ins for missing models/data/toolchains.
        os.environ[key] = str(
            runtime_tmp if key in ("TMPDIR", "TMP", "TEMP") else root / suffix
        )
    # CPFS can fail when importing generated Python modules (EIO/ESTALE).
    # Match bootstrap/paths.sh: local, per-user and stable across runs. Let
    # Inductor create its cache on demand; do not reuse an inherited CPFS path.
    os.environ["TORCHINDUCTOR_CACHE_DIR"] = f"/tmp/mopd-torchinductor-{os.getuid()}"
    # Triton loads compiled kernels during generation too. Do not inherit a
    # shared-filesystem cache; match the shell's optional per-job override.
    os.environ["TRITON_CACHE_DIR"] = (
        os.environ.get("OPD_TRITON_CACHE_DIR") or f"/tmp/mopd-triton-{os.getuid()}"
    )
    if os.environ.get("OPD_PYCACHE_DIR"):
        os.environ["PYTHONPYCACHEPREFIX"] = os.environ["OPD_PYCACHE_DIR"]
    os.environ["RAY_TMPDIR"] = ray_temp_dir()
    # Match bootstrap/paths.sh before ray.init(): training rollout and validation
    # share this session-wide limit, as do standalone evaluation environments.
    os.environ["RAY_worker_maximum_startup_concurrency"] = (
        os.environ.get("RAY_worker_maximum_startup_concurrency") or "16"
    )
    # Keep vLLM's socket directory local and independent of general temp files.
    # Shared filesystems such as CPFS may reject bind() even on a short path.
    os.environ["VLLM_RPC_BASE_PATH"] = os.environ.get("VLLM_RPC_BASE_PATH") or "/tmp/mopd-vllm"
    Path(os.environ["VLLM_RPC_BASE_PATH"]).mkdir(parents=True, exist_ok=True)
    # tempfile/native tools need an existing directory. Every other destination
    # except vLLM's IPC base is created by the component that writes to it.
    runtime_tmp.mkdir(parents=True, exist_ok=True)
    # Keep Python's cached temporary directory consistent with TMPDIR.
    tempfile.tempdir = str(runtime_tmp)
    os.environ.update(_CONTROL_ENVIRONMENT)
    for key, suffix in FILE_ENVIRONMENT.items():
        os.environ[key] = str(root / suffix)
    python_paths = [str(CODE_ROOT)]
    if os.environ.get("OPD_REQUIRE_TPU") == "1":
        python_paths.append(str(CODE_ROOT / "agent_system/environments/env_package/alfworld"))
        # Shared FUSE mounts (e.g. gcsfuse) can deadlock when concurrent Ray env
        # workers lock SQLite files under XDG_* (such as onnxruntime.db).
        uid = os.getuid()
        for xdg_key, xdg_sub in (
            ("XDG_CACHE_HOME", "cache"),
            ("XDG_CONFIG_HOME", "config"),
            ("XDG_DATA_HOME", "data"),
            ("XDG_STATE_HOME", "state"),
        ):
            os.environ[xdg_key] = f"/tmp/mopd-xdg-{xdg_sub}-{uid}"
    os.environ.update({
        "AGENTIC_OPD_ROOT": str(root), "PYTHONPATH": os.pathsep.join(python_paths),
        "AGENTIC_OPD_CODE_ROOT": str(CODE_ROOT),
    })
    prefix = (root / "conda-envs/mopd_eval").resolve()
    sys_env = Path(sys.prefix).expanduser().resolve()
    tpu_default_env = Path("/tmp/mopd-tpu-venv")
    def _has_jvm(env_dir: Path) -> bool:
        return any((env_dir / rel).is_file() for rel in ("lib/server/libjvm.so", "lib/jvm/lib/server/libjvm.so"))

    if os.environ.get("AGENTIC_OPD_ENV"):
        active_env = Path(os.environ["AGENTIC_OPD_ENV"]).expanduser().resolve()
    elif _has_jvm(sys_env):
        active_env = sys_env
    elif _has_jvm(prefix):
        active_env = prefix
    elif _has_jvm(tpu_default_env):
        active_env = tpu_default_env.resolve()
    else:
        active_env = prefix
    if not (root / "conda-envs/cuda-toolkit").is_dir() and (active_env / "bin/nvcc").is_file():
        os.environ["CUDA_HOME"] = str(active_env)
        os.environ["CUDA_PATH"] = str(active_env)
    # JAVA_HOME alone cannot override an inherited system libjvm search path.
    # Pin PyJNIus explicitly, and give child processes the same library order.
    explicit_jvm = os.environ.get("OPD_JVM_PATH", "").strip()
    candidates = [Path(explicit_jvm).expanduser().resolve()] if explicit_jvm else []
    for env_dir in (active_env, sys_env, prefix, tpu_default_env):
        for rel in ("lib/server/libjvm.so", "lib/jvm/lib/server/libjvm.so"):
            cand = env_dir / rel
            if cand not in candidates:
                candidates.append(cand)
    jvm_path = next((path for path in candidates if path.is_file()), None)
    if jvm_path is None:
        raise FileNotFoundError(f"Missing project JVM: {candidates}")
    if jvm_path.is_symlink():
        jvm_path = jvm_path.resolve()
    os.environ["JAVA_HOME"] = str(jvm_path.parents[2])
    jvm_dir = str(jvm_path.parent)
    os.environ["JVM_PATH"] = str(jvm_path)
    prefix_libs = [jvm_dir]
    env_lib_dir = active_env / "lib"
    if (env_lib_dir / "libstdc++.so.6").is_file() and str(env_lib_dir) != jvm_dir:
        prefix_libs.append(str(env_lib_dir))
    library_paths = [
        path for path in os.environ.get("LD_LIBRARY_PATH", "").split(os.pathsep)
        if path and path not in prefix_libs
    ]
    os.environ["LD_LIBRARY_PATH"] = os.pathsep.join([*prefix_libs, *library_paths])
    os.environ["AGENTIC_OPD_ENV"] = str(active_env)
    java_prefs = os.environ.get("OPD_JAVA_PREFS_DIR") or root / "cache/java-prefs"
    os.environ["JAVA_TOOL_OPTIONS"] = (
        f"-Djava.io.tmpdir={runtime_tmp} "
        f"-Djava.util.prefs.userRoot={java_prefs} -XX:-UsePerfData"
    )
    if "expandable_segments" in os.environ.get("PYTORCH_CUDA_ALLOC_CONF", ""):
        raise ValueError("vLLM sleep mode is incompatible with expandable_segments; unset PYTORCH_CUDA_ALLOC_CONF")
    return root


def ray_environment():
    """Return env_vars for Ray after configure_paths(), excluding GPU assignment.

    Use an explicit allowlist: *_CACHE_DIR misses FlashInfer's workspace base,
    TileLang's temporary directory, XDG roots and Java preferences. HOME and
    CUDA_VISIBLE_DEVICES stay under the user's and Ray's respective control.
    """
    keys = set(PATH_ENVIRONMENT) | set(FILE_ENVIRONMENT) | set(_CONTROL_ENVIRONMENT) | {
        "AGENTIC_OPD_ROOT", "AGENTIC_OPD_CODE_ROOT", "AGENTIC_OPD_ENV",
        "PYTHONPATH", "PATH", "CONDA_PREFIX", "JAVA_HOME", "JAVA_TOOL_OPTIONS",
        "JVM_PATH", "LD_LIBRARY_PATH",
        "PYTORCH_CUDA_ALLOC_CONF", "PYTORCH_ALLOC_CONF",
        "RAY_TMPDIR", "OPD_RAY_TMPDIR", "VLLM_RPC_BASE_PATH",
        "RAY_AUTH_MODE", "RAY_AUTH_TOKEN",
        "RAY_worker_maximum_startup_concurrency",
        "RAY_EXPERIMENTAL_NOSET_TPU_VISIBLE_CHIPS",
        "RAY_EXPERIMENTAL_NOSET_CUDA_VISIBLE_DEVICES",
        "TORCHINDUCTOR_CACHE_DIR",
        "TRITON_CACHE_DIR", "OPD_TRITON_CACHE_DIR",
        "OPD_PYCACHE_DIR", "OPD_JAVA_PREFS_DIR", "OPD_REQUIRE_TPU",
        "OPD_STAGE_DIR", "OPD_GCSFUSE_ROOT",
        "JE_ARROW_MALLOC_CONF", "VLLM_ENABLE_V1_MULTIPROCESSING", "JAX_PLATFORMS",
        "JAX_COMPILATION_CACHE_DIR", "JAX_ENABLE_COMPILATION_CACHE", "JAX_PERSISTENT_CACHE_MIN_COMPILE_TIME_SECS",
        "OPD_MAX_COMPILED_BUCKETS", "OPD_VLLM_MEM_UTIL_CAP", "OPD_TPU_MAX_HBM_MIB", "LIBTPU_INIT_ARGS",
        "OPD_MAX_CPU_TEACHERS",
        "MOPD_TPU_GLOO_PORT", "MOPD_TPU_GLOO_TIMEOUT", "OPD_DISABLE_PREFIX_CACHE", "AGENTIC_OPD_RETRIEVER_THREADS", "OPD_VAL_SEARCH_BATCH_SIZE", "OPD_TPU_SYNC_TIMEOUT",
        "MOPD_RETRIEVER_MAX_BATCH", "MOPD_RETRIEVER_BATCH_WINDOW_MS", "MOPD_RETRIEVER_CACHE_SIZE", "OPD_JVM_PATH",
        "OPD_MATH_WORKERS", "OPD_EVALPLUS_WORKERS", "OPD_LCB_WORKERS",
    }
    return {key: os.environ[key] for key in sorted(keys) if key in os.environ}


def within_workspace(path, root=PROJECT_ROOT):
    resolved = Path(path).resolve()
    if not resolved.is_relative_to(Path(root).resolve()):
        raise ValueError(f"Output must be inside {root}: {resolved}")
    return resolved


def run_output_directory(value, default, root):
    """Resolve an explicit output directory without appending a run name."""
    path = Path(value).expanduser() if value is not None else Path(default)
    if not path.is_absolute():
        raise ValueError(f"Output directory must be an absolute path: {path}")
    return within_workspace(path, root)


def configure_mopd_outputs(args):
    """Resolve one run name into all MOPD destinations, without creating them."""
    root = Path(args.project_root).resolve()
    name = args.run_name
    if name is None:
        if args.command == "train":
            from opd.benchmarks.catalog import canonical_domain
            label = "mopd_" + "_".join(canonical_domain(domain) for domain in args.domains.split(","))
        else:
            from opd.models import resolve_model
            label = "eval_batch" if args.command == "eval-batch" else "eval_" + resolve_model(args.model).name
        name = f"{label}_{time.strftime('%Y%m%d_%H%M%S')}_{uuid.uuid4().hex[:6]}"
    # Nested experiment names are supported, but must remain under each base.
    if not name.strip() or Path(name).is_absolute() or any(part in {"", ".", ".."} for part in name.split("/")):
        raise ValueError("Run name must be a nonempty relative name, optionally with subdirectories; '.' and '..' are not allowed")
    args.run_name = name
    base = "train_details" if args.command == "train" else "results_eval"
    args.output_dir = str(run_output_directory(args.output_dir, root / base / name, root))
    if args.command == "train":
        args.checkpoint_dir = str(run_output_directory(args.checkpoint_dir, root / "checkpoints" / name, root))
    log_command = "eval" if args.command == "eval-batch" else args.command
    return within_workspace(root / "logs" / log_command / name / "console.log", root)
