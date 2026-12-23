"""Cache isolation and worker propagation, without starting Ray or a GPU."""

import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

import pytest

from opd import runtime


@pytest.mark.parametrize("inherited", [None, "", "/system/java8/server:/cuda/lib64"])
def test_project_jvm_overrides_inherited_settings_without_losing_libraries(monkeypatch, tmp_path, project_jvm, inherited):
    project_jvm(tmp_path)
    monkeypatch.setattr(os, "environ", dict(os.environ))
    monkeypatch.setattr(tempfile, "tempdir", tempfile.tempdir)
    monkeypatch.setenv("JAVA_HOME", "/system/java8")
    monkeypatch.setenv("JVM_PATH", "/system/java8/server/libjvm.so")
    monkeypatch.delenv("LD_LIBRARY_PATH", raising=False)
    jvm_dir = str(tmp_path / "conda-envs/mopd_eval/lib/server")
    if inherited is not None:
        # Duplicate project entries and empty components must not accumulate.
        monkeypatch.setenv("LD_LIBRARY_PATH", f"{inherited}:{jvm_dir}::{jvm_dir}")
    runtime.configure_paths(tmp_path)
    expected = os.pathsep.join([jvm_dir, *([inherited] if inherited else [])])
    assert os.environ["JAVA_HOME"] == str(tmp_path / "conda-envs/mopd_eval")
    assert os.environ["JVM_PATH"] == f"{jvm_dir}/libjvm.so"
    assert os.environ["LD_LIBRARY_PATH"] == expected
    runtime.configure_paths(tmp_path)
    assert os.environ["LD_LIBRARY_PATH"] == expected
    env = runtime.ray_environment()
    assert env["JVM_PATH"] == f"{jvm_dir}/libjvm.so"
    assert env["LD_LIBRARY_PATH"] == expected


def test_missing_project_jvm_fails_instead_of_falling_back_to_system_java(monkeypatch, tmp_path):
    monkeypatch.setattr(os, "environ", dict(os.environ))
    monkeypatch.setattr(tempfile, "tempdir", tempfile.tempdir)
    with pytest.raises(FileNotFoundError, match="Missing project JVM:"):
        runtime.configure_paths(tmp_path)


def test_runtime_overrides_external_paths_and_preserves_home(monkeypatch, tmp_path, project_jvm):
    project_jvm(tmp_path)
    existing = set(tmp_path.rglob("*"))
    original_home = os.environ.get("HOME")
    isolated = dict(os.environ)
    for key in runtime.PATH_ENVIRONMENT:
        isolated[key] = "/external/cache/should/not/be/used"
    monkeypatch.setattr(os, "environ", isolated)
    monkeypatch.setattr(tempfile, "tempdir", "/previously/cached/tmp")
    root = runtime.configure_paths(tmp_path)
    assert os.environ.get("HOME") == original_home
    for key in runtime.PATH_ENVIRONMENT:
        target = Path(os.environ[key])
        if key in ("TMPDIR", "TMP", "TEMP"):
            assert target == Path("/tmp/mopd-tmp"), key
        else:
            assert target.is_relative_to(root), key
    assert set(root.rglob("*")) == existing
    assert "-Djava.io.tmpdir=/tmp/mopd-tmp " in os.environ["JAVA_TOOL_OPTIONS"]
    assert str(root / "cache/java-prefs") in os.environ["JAVA_TOOL_OPTIONS"]
    assert tempfile.gettempdir() == "/tmp/mopd-tmp"
    with tempfile.TemporaryFile() as stream:
        stream.write(b"temporary files still work without pre-created caches")


def test_tpu_workers_inherit_local_caches_and_bundled_alfworld(monkeypatch, tmp_path, project_jvm):
    project_jvm(tmp_path)
    monkeypatch.setattr(os, "environ", dict(os.environ))
    monkeypatch.setattr(tempfile, "tempdir", tempfile.tempdir)
    monkeypatch.setenv("OPD_REQUIRE_TPU", "1")
    monkeypatch.setenv("OPD_PYCACHE_DIR", str(tmp_path / "local-pycache"))
    monkeypatch.setenv("OPD_JAVA_PREFS_DIR", str(tmp_path / "local-prefs"))
    runtime.configure_paths(tmp_path)
    env = runtime.ray_environment()
    assert env["PYTHONPYCACHEPREFIX"] == env["OPD_PYCACHE_DIR"] == str(tmp_path / "local-pycache")
    assert f"-Djava.util.prefs.userRoot={env['OPD_JAVA_PREFS_DIR']} " in env["JAVA_TOOL_OPTIONS"]
    assert env["XDG_CACHE_HOME"] == f"/tmp/mopd-xdg-cache-{os.getuid()}"
    assert env["XDG_CONFIG_HOME"] == f"/tmp/mopd-xdg-config-{os.getuid()}"
    assert env["ORT_DISABLE_ALL_TELEMETRY"] == "1"
    assert str(runtime.CODE_ROOT / "agent_system/environments/env_package/alfworld") in env["PYTHONPATH"].split(os.pathsep)


def test_ray_environment_forwards_special_paths_not_gpu_or_secrets(monkeypatch, tmp_path, project_jvm):
    project_jvm(tmp_path)
    monkeypatch.setattr(os, "environ", dict(os.environ))
    monkeypatch.setattr(tempfile, "tempdir", tempfile.tempdir)
    monkeypatch.setenv("OPD_RAY_TMPDIR", "/tmp/mopd-ray-custom")
    monkeypatch.setenv("OPD_MAX_COMPILED_BUCKETS", "16")
    monkeypatch.setenv("OPD_VLLM_MEM_UTIL_CAP", "0.15")
    monkeypatch.setenv("OPD_TPU_MAX_HBM_MIB", "44000")
    monkeypatch.setenv("OPD_MAX_CPU_TEACHERS", "8")
    monkeypatch.setenv("LIBTPU_INIT_ARGS", "--xla_tpu_max_hbm_size_mib=44000")
    runtime.configure_paths(tmp_path)
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "3")
    monkeypatch.setenv("UNRELATED_API_SECRET", "not-for-workers")
    env = runtime.ray_environment()
    assert all(env[key] == os.environ[key] for key in runtime.PATH_ENVIRONMENT)
    assert all(env[key] == "/tmp/mopd-tmp" for key in ("TMPDIR", "TMP", "TEMP"))
    for key in ("TILELANG_TMP_DIR", "FLASHINFER_WORKSPACE_BASE", "XDG_CONFIG_HOME",
                "JAVA_TOOL_OPTIONS", "TORCH_EXTENSIONS_DIR", "TEST_DATA_ROOT_PATH",
                "RAY_TMPDIR", "OPD_RAY_TMPDIR", "VLLM_RPC_BASE_PATH", "JVM_PATH", "LD_LIBRARY_PATH",
                "TORCHINDUCTOR_CACHE_DIR", "TRITON_CACHE_DIR",
                "OPD_MAX_COMPILED_BUCKETS", "OPD_VLLM_MEM_UTIL_CAP",
                "OPD_TPU_MAX_HBM_MIB", "OPD_MAX_CPU_TEACHERS", "LIBTPU_INIT_ARGS"):
        assert key in env
    assert env["TORCHINDUCTOR_CACHE_DIR"] == f"/tmp/mopd-torchinductor-{os.getuid()}"
    assert env["JVM_PATH"] == str(tmp_path / "conda-envs/mopd_eval/lib/server/libjvm.so")
    assert env["LD_LIBRARY_PATH"] == os.environ["LD_LIBRARY_PATH"]
    assert env["RAY_TMPDIR"] == env["OPD_RAY_TMPDIR"] == "/tmp/mopd-ray-custom"
    assert env["VLLM_RPC_BASE_PATH"] == os.environ["VLLM_RPC_BASE_PATH"]
    assert "HOME" not in env
    assert "CUDA_VISIBLE_DEVICES" not in env
    assert "UNRELATED_API_SECRET" not in env


@pytest.mark.parametrize("override", [None, "", "custom"])
def test_triton_cache_is_local_overridable_and_identical_in_shell_python_and_ray(
    monkeypatch, tmp_path, project_jvm, override,
):
    project_jvm(tmp_path)
    monkeypatch.setattr(os, "environ", dict(os.environ))
    monkeypatch.setattr(tempfile, "tempdir", tempfile.tempdir)
    monkeypatch.delenv("OPD_TRITON_CACHE_DIR", raising=False)
    custom = str(tmp_path / "local-triton-job")
    if override is not None:
        monkeypatch.setenv("OPD_TRITON_CACHE_DIR", custom if override else "")
    monkeypatch.setenv("TRITON_CACHE_DIR", str(tmp_path / "old-cpfs-cache"))
    expected = custom if override == "custom" else f"/tmp/mopd-triton-{os.getuid()}"
    bootstrap = runtime.CODE_ROOT / "bootstrap/paths.sh"
    result = subprocess.run(
        ["bash", "-c", 'source "$1"; printf "%s" "$TRITON_CACHE_DIR"', "--", str(bootstrap)],
        check=True, capture_output=True, text=True, env=dict(os.environ),
    )
    assert result.stdout == expected
    runtime.configure_paths(tmp_path)
    assert os.environ["TRITON_CACHE_DIR"] == expected
    env = runtime.ray_environment()
    assert env["TRITON_CACHE_DIR"] == expected
    if override is None:
        assert "OPD_TRITON_CACHE_DIR" not in env
    else:
        assert env["OPD_TRITON_CACHE_DIR"] == (custom if override else "")
    assert not Path(custom).exists()  # Triton creates the cache when used.
    assert not (tmp_path / "old-cpfs-cache").exists()


@pytest.mark.parametrize("override", [False, True])
def test_triton_reads_and_writes_actual_local_cache_without_gpu(tmp_path, project_jvm, override):
    project_jvm(tmp_path)
    script = r'''
import os, shutil, sys, uuid
from pathlib import Path
from opd.runtime import configure_paths, ray_environment
root = configure_paths(sys.argv[1])
from triton.runtime.cache import get_cache_manager
expected = Path(sys.argv[2])
assert ray_environment()["TRITON_CACHE_DIR"] == str(expected)
key = uuid.uuid4().hex
manager = get_cache_manager(key)
directory = Path(manager.cache_dir)
assert directory.parent == expected, directory
try:
    data = b"opd-local-triton-cache-probe"
    path = Path(manager.put(data, "probe.bin"))
    manager.put_group("probe.json", {"probe.bin": str(path)})
    reloaded = get_cache_manager(key)
    assert Path(reloaded.get_file("probe.bin")).read_bytes() == data
    assert reloaded.get_group("probe.json")["probe.bin"] == str(path)
    assert not (root / "cache/triton").exists()
    print("OPD_TRITON_LOCAL_OK", path)
finally:
    shutil.rmtree(directory)  # Only this test's random cache key.
'''
    env = dict(os.environ, PYTHONPATH=str(runtime.CODE_ROOT), PYTHONDONTWRITEBYTECODE="1",
               CUDA_VISIBLE_DEVICES="", TRITON_CACHE_DIR=str(tmp_path / "cache/triton"))
    env.pop("OPD_TRITON_CACHE_DIR", None)
    with tempfile.TemporaryDirectory(prefix="mopd-triton-test-", dir="/tmp") as local:
        expected = local if override else f"/tmp/mopd-triton-{os.getuid()}"
        if override:
            env["OPD_TRITON_CACHE_DIR"] = local
        result = subprocess.run([sys.executable, "-B", "-c", script, str(tmp_path), expected],
                                env=env, text=True, capture_output=True, check=True, timeout=30)
    assert "OPD_TRITON_LOCAL_OK" in result.stdout


@pytest.mark.parametrize("override", [None, "", "/tmp/mopd-ray-custom"])
def test_long_workspace_keeps_ray_socket_paths_valid(monkeypatch, tmp_path, override, project_jvm):
    from ray._private.utils import validate_socket_filepath

    monkeypatch.setattr(os, "environ", dict(os.environ))
    monkeypatch.setattr(tempfile, "tempdir", tempfile.tempdir)
    monkeypatch.delenv("OPD_RAY_TMPDIR", raising=False)
    if override is not None:
        monkeypatch.setenv("OPD_RAY_TMPDIR", override)
    root = tmp_path / ("long-workspace-" * 6)
    project_jvm(root)
    existing = set(root.rglob("*"))
    monkeypatch.setenv("RAY_TMPDIR", str(root / ".ray"))
    runtime.configure_paths(root)
    expected = override or "/tmp/mopd-ray"
    assert runtime.ray_temp_dir() == os.environ["RAY_TMPDIR"] == expected
    # Exercise the same path validation used by Ray, including its session and
    # socket suffix. The old workspace-relative destination fails this check.
    suffix = "session_2026-11-16_12-00-00_123456_1234567/sockets/plasma_store"
    with pytest.raises(OSError, match="AF_UNIX path length"):
        validate_socket_filepath(str(root / ".ray" / suffix))
    validate_socket_filepath(str(Path(expected) / suffix))
    assert set(root.rglob("*")) == existing


def test_relative_ray_temp_override_is_rejected(monkeypatch):
    monkeypatch.setenv("OPD_RAY_TMPDIR", "relative/ray")
    with pytest.raises(ValueError, match="short absolute path"):
        runtime.ray_temp_dir()


@pytest.mark.parametrize("override", [None, "", "custom"])
def test_vllm_ipc_directory_is_created_and_forwarded(monkeypatch, tmp_path, override, project_jvm):
    monkeypatch.setattr(os, "environ", dict(os.environ))
    monkeypatch.setattr(tempfile, "tempdir", tempfile.tempdir)
    monkeypatch.delenv("VLLM_RPC_BASE_PATH", raising=False)
    expected = str(tmp_path / "custom-ipc") if override == "custom" else "/tmp/mopd-vllm"
    if override is not None:
        monkeypatch.setenv("VLLM_RPC_BASE_PATH", expected if override else "")
    root = tmp_path / ("long-project-directory-" * 5)
    project_jvm(root)
    existing = set(root.rglob("*"))
    runtime.configure_paths(root)
    assert os.environ["VLLM_RPC_BASE_PATH"] == expected
    assert runtime.ray_environment()["VLLM_RPC_BASE_PATH"] == expected
    assert Path(expected).is_dir()
    assert tempfile.gettempdir() == "/tmp/mopd-tmp"
    assert set(root.rglob("*")) == existing


@pytest.mark.parametrize("override", [None, "", "/tmp/mopd-ray-custom"])
def test_bootstrap_and_python_runtime_agree_on_all_cache_destinations(monkeypatch, tmp_path, override, project_jvm):
    project_jvm(tmp_path)
    monkeypatch.setattr(os, "environ", dict(os.environ))
    monkeypatch.setattr(tempfile, "tempdir", tempfile.tempdir)
    monkeypatch.delenv("OPD_RAY_TMPDIR", raising=False)
    if override is not None:
        monkeypatch.setenv("OPD_RAY_TMPDIR", override)
    monkeypatch.setenv("RAY_TMPDIR", "/previously/inherited/ray")
    monkeypatch.setenv("TORCHINDUCTOR_CACHE_DIR", str(tmp_path / "old-cpfs-cache"))
    monkeypatch.delenv("VLLM_RPC_BASE_PATH", raising=False)
    ipc_path = str(tmp_path / "custom-ipc") if override else "/tmp/mopd-vllm"
    if override is not None:
        monkeypatch.setenv("VLLM_RPC_BASE_PATH", ipc_path if override else "")
    # A fresh copy detects eager mkdir calls even if the real workspace already
    # contains caches from previous jobs.
    bootstrap = tmp_path / "MOPD-Bench/bootstrap/paths.sh"
    bootstrap.parent.mkdir(parents=True)
    shutil.copyfile(runtime.CODE_ROOT / "bootstrap/paths.sh", bootstrap)
    script = "import json,os; print(json.dumps(dict(os.environ)))"
    result = subprocess.run(
        ["bash", "-c", 'source "$1"; "$2" -c "$3"', "--",
         str(bootstrap), sys.executable, script],
        check=True, capture_output=True, text=True, env=dict(os.environ),
    )
    env = json.loads(result.stdout)
    assert env["VLLM_RPC_BASE_PATH"] == ipc_path
    assert Path(ipc_path).is_dir()
    assert env.get("HOME") == os.environ.get("HOME")
    for key, suffix in runtime.PATH_ENVIRONMENT.items():
        expected = "/tmp/mopd-tmp" if key in ("TMPDIR", "TMP", "TEMP") else str(tmp_path / suffix)
        assert env[key] == expected, key
    assert env["PYTHONDONTWRITEBYTECODE"] == "1"
    for key in ("RAY_DEDUP_LOGS", "RAY_DEDUP_LOGS_SKIP_REGEX"):
        assert env[key] == runtime._CONTROL_ENVIRONMENT[key]
    runtime.configure_paths(tmp_path)
    assert all(env[key] == os.environ[key] for key in runtime.PATH_ENVIRONMENT)
    assert env["JAVA_TOOL_OPTIONS"] == os.environ["JAVA_TOOL_OPTIONS"]
    for key in ("JAVA_HOME", "JVM_PATH", "LD_LIBRARY_PATH"):
        assert env[key] == os.environ[key]
    assert env["RAY_TMPDIR"] == os.environ["RAY_TMPDIR"] == runtime.ray_temp_dir()
    assert env["VLLM_RPC_BASE_PATH"] == os.environ["VLLM_RPC_BASE_PATH"]
    assert env["TORCHINDUCTOR_CACHE_DIR"] == os.environ["TORCHINDUCTOR_CACHE_DIR"] == f"/tmp/mopd-torchinductor-{os.getuid()}"
    expected_dirs = {"MOPD-Bench", "conda-envs"} | ({"custom-ipc"} if override else set())
    assert {path.name for path in tmp_path.iterdir()} == expected_dirs


def test_inductor_loads_generated_python_from_local_cache_without_gpu(tmp_path, project_jvm):
    project_jvm(tmp_path)
    # Exercise the generated .py write/import path that failed on CPFS. Use a
    # fresh interpreter so configuration precedes any compiler cache lookup.
    script = r'''
import os, sys
from pathlib import Path
from opd.runtime import configure_paths, ray_environment
root = configure_paths(sys.argv[1])
from torch._inductor.codecache import PyCodeCache
from torch._inductor.runtime.runtime_utils import cache_dir
import torch
expected = Path(f"/tmp/mopd-torchinductor-{os.getuid()}")
assert Path(cache_dir()) == expected
assert ray_environment()["TORCHINDUCTOR_CACHE_DIR"] == str(expected)
module = PyCodeCache.load("def check_cache():\n    return 42\n")
assert module.check_cache() == 42
assert Path(module.__file__).is_relative_to(expected), module.__file__
PyCodeCache.cache_clear()
reloaded = PyCodeCache.load("def check_cache():\n    return 42\n")
assert reloaded.check_cache() == 42 and reloaded.__file__ == module.__file__
assert not (root / "cache/torchinductor").exists()
assert not torch.cuda.is_initialized()
print("OPD_INDUCTOR_LOCAL_OK", module.__file__)
'''
    env = dict(os.environ, PYTHONPATH=str(runtime.CODE_ROOT), PYTHONDONTWRITEBYTECODE="1",
               CUDA_VISIBLE_DEVICES="", TORCHINDUCTOR_CACHE_DIR=str(tmp_path / "cache/torchinductor"))
    result = subprocess.run([sys.executable, "-B", "-c", script, str(tmp_path)],
                            env=env, text=True, capture_output=True, check=True, timeout=60)
    assert "OPD_INDUCTOR_LOCAL_OK" in result.stdout, result.stdout


def test_fast_downward_loads_and_removes_local_temporary_library(tmp_path, project_jvm):
    project_jvm(tmp_path)
    # The library stays loaded while its temporary file is removed. Exercise
    # that native-file lifecycle in a subprocess without starting an environment.
    script = r'''
import importlib.util, sys, tempfile
from pathlib import Path
from opd.runtime import configure_paths
if importlib.util.find_spec("fast_downward") is None:
    print("OPD_DOWNWARD_SKIP")
    raise SystemExit(0)
tempfile.tempdir = str(Path(sys.argv[1]) / "previous-shared-tmp")
configure_paths(sys.argv[1])
assert tempfile.gettempdir() == "/tmp/mopd-tmp"
import fast_downward
lib = fast_downward.load_lib()
try:
    loaded_path = Path(lib._name)
    assert loaded_path.is_relative_to("/tmp/mopd-tmp"), loaded_path
    assert not loaded_path.parent.exists(), loaded_path
finally:
    fast_downward.close_lib(lib)
print("OPD_DOWNWARD_OK")
'''
    env = dict(os.environ, PYTHONPATH=str(runtime.CODE_ROOT), PYTHONDONTWRITEBYTECODE="1",
               PYTHONNOUSERSITE="1", CUDA_VISIBLE_DEVICES="")
    result = subprocess.run([sys.executable, "-B", "-c", script, str(tmp_path)],
                            env=env, text=True, capture_output=True, check=True, timeout=30)
    if "OPD_DOWNWARD_SKIP" in result.stdout:
        pytest.skip("Fast Downward is not installed")
    assert "OPD_DOWNWARD_OK" in result.stdout, result.stdout


def test_bootstrap_creates_its_log_directory_when_setup_runs(tmp_path):
    bootstrap = tmp_path / "MOPD-Bench/bootstrap"
    bootstrap.mkdir(parents=True)
    for name in ("paths.sh", "start.sh"):
        shutil.copyfile(runtime.CODE_ROOT / "bootstrap" / name, bootstrap / name)
    (bootstrap / "run.sh").write_text("#!/usr/bin/env bash\nprintf 'setup-test-output\\n'\n")
    subprocess.run(["bash", str(bootstrap / "start.sh")], check=True, capture_output=True, text=True)
    logs = list((tmp_path / "logs/bootstrap").glob("bootstrap_*.log"))
    assert len(logs) == 1
    assert logs[0].read_text() == "setup-test-output\n"
    assert not (tmp_path / "cache").exists()


def test_ray_filters_capacity_advisory_but_preserves_real_errors(tmp_path, project_jvm):
    project_jvm(tmp_path)
    # A fresh interpreter matters: Ray captures the filter at import time.
    script = r'''
import sys
from opd.runtime import configure_paths, ray_environment
configure_paths(sys.argv[1])
from ray._private.ray_logging import stderr_deduplicator, stdout_deduplicator
assert "RAY_DEDUP_LOGS_SKIP_REGEX" in ray_environment()
advisory = "[2026-11-05 E 123] file_system_monitor.cc:116: /project/.ray/session is over 95% full, available space: 238.786 GB; capacity: 7096.47 GB. Object creation will fail if spilling is required."
errors = ["OutOfDiskError: Failed to create object", "CUDA out of memory", "Traceback (most recent call last):", "file_system_monitor.cc:116: failed to read filesystem statistics"]
for deduplicator in (stderr_deduplicator, stdout_deduplicator):
    batches = deduplicator.deduplicate({"ip": "127.0.0.1", "pid": "raylet", "lines": [advisory, advisory, *errors]})
    assert [line for batch in batches for line in batch["lines"]] == errors
    assert not deduplicator.flush()
print("RAY_FILTER_OK")
'''
    env = dict(os.environ, PYTHONPATH=str(runtime.CODE_ROOT), PYTHONDONTWRITEBYTECODE="1",
               CUDA_VISIBLE_DEVICES="", RAY_DEDUP_LOGS="0")
    env.pop("RAY_DEDUP_LOGS_ALLOW_REGEX", None)
    result = subprocess.run([sys.executable, "-B", "-c", script, str(tmp_path)],
                            env=env, text=True, capture_output=True, check=True, timeout=30)
    assert "RAY_FILTER_OK" in result.stdout


def test_vllm_uses_local_ipc_for_cross_process_messages(tmp_path, project_jvm):
    # Use the installed vLLM address generator and real ZMQ IPC, but do not
    # load a model or initialize CUDA. Import after configuring the paths.
    script = r'''
import importlib.util, os, subprocess, sys
from pathlib import Path
from opd.runtime import configure_paths
if importlib.util.find_spec("vllm") is None:
    print("OPD_IPC_SKIP")
    raise SystemExit(0)
root = configure_paths(sys.argv[1])
from vllm.utils.network_utils import get_open_zmq_ipc_path
import torch
import zmq
address = get_open_zmq_ipc_path()
socket_path = Path(address.removeprefix("ipc://"))
assert socket_path.parent == Path("/tmp/mopd-vllm"), address
assert not socket_path.is_relative_to(root)
assert len(os.fsencode(socket_path)) <= 107
child = None
context = zmq.Context()
server = context.socket(zmq.PAIR)
server.setsockopt(zmq.LINGER, 0)
server.setsockopt(zmq.RCVTIMEO, 10000)
server.setsockopt(zmq.SNDTIMEO, 10000)
try:
    server.bind(address)
    client_code = """
import sys, zmq
context = zmq.Context()
socket = context.socket(zmq.PAIR)
socket.setsockopt(zmq.LINGER, 0)
socket.setsockopt(zmq.RCVTIMEO, 10000)
socket.setsockopt(zmq.SNDTIMEO, 10000)
try:
    socket.connect(sys.argv[1])
    socket.send(b'ping')
    assert socket.recv() == b'pong'
finally:
    socket.close()
    context.term()
"""
    child = subprocess.Popen([sys.executable, "-c", client_code, address])
    assert server.recv() == b'ping'
    server.send(b'pong')
    assert child.wait(timeout=15) == 0
    assert not torch.cuda.is_initialized()
    print("OPD_IPC_OK", address)
finally:
    if child is not None and child.poll() is None:
        child.kill()
        child.wait()
    server.close()
    context.term()
    socket_path.unlink(missing_ok=True)
'''
    env = dict(os.environ, PYTHONPATH=str(runtime.CODE_ROOT), PYTHONDONTWRITEBYTECODE="1",
               PYTHONNOUSERSITE="1", CUDA_VISIBLE_DEVICES="")
    env.pop("VLLM_RPC_BASE_PATH", None)
    root = tmp_path / ("long-project-directory-" * 5)
    project_jvm(root)
    result = subprocess.run([sys.executable, "-B", "-c", script, str(root)],
                            env=env, text=True, capture_output=True, check=True, timeout=60)
    if "OPD_IPC_SKIP" in result.stdout:
        pytest.skip("vLLM is not installed")
    assert "OPD_IPC_OK" in result.stdout, result.stdout


def test_installed_libraries_resolve_actual_cache_overrides_without_gpu(tmp_path, project_jvm):
    project_jvm(tmp_path)
    # Optional integration check against the installed versions; no JIT compile,
    # model loading, Ray startup, downloads, or CUDA context are required.
    script = r'''
import importlib.util, json, os, sys
from pathlib import Path
sys.path.insert(0, sys.argv[1])
from opd.runtime import configure_paths
root = configure_paths(sys.argv[2])
if any(importlib.util.find_spec(name) is None for name in ("tilelang", "flashinfer", "cutlass")):
    print("OPD_RUNTIME_SKIP")
    raise SystemExit(0)
from tilelang.env import env
from flashinfer.jit import env as flashinfer_env
from cutlass.base_dsl.cache_helpers import get_default_generated_ir_path
import torch
paths = {
    "tilelang_cache": env.TILELANG_CACHE_DIR,
    "tilelang_tmp": env.TILELANG_TMP_DIR,
    "flashinfer_cache": str(flashinfer_env.FLASHINFER_CACHE_DIR),
    "flashinfer_workspace": str(flashinfer_env.FLASHINFER_WORKSPACE_DIR),
    "cutlass_cache": get_default_generated_ir_path(),
}
assert paths["tilelang_cache"] == os.environ["TILELANG_CACHE_DIR"]
assert paths["tilelang_tmp"] == os.environ["TILELANG_TMP_DIR"]
assert paths["flashinfer_cache"] == str(Path(os.environ["FLASHINFER_WORKSPACE_BASE"]) / ".cache/flashinfer")
assert paths["cutlass_cache"] == os.environ["CUTE_DSL_CACHE_DIR"]
assert all(Path(p).is_relative_to(root) for p in paths.values())
assert not torch.cuda.is_initialized()
print("OPD_RUNTIME_OK " + json.dumps(paths))
'''
    env = dict(os.environ, CUDA_VISIBLE_DEVICES="", FLASHINFER_CUDA_ARCH_LIST="9.0a",
               TMPDIR=str(tmp_path), PYTHONDONTWRITEBYTECODE="1", PYTHONNOUSERSITE="1")
    result = subprocess.run(
        [sys.executable, "-c", script, str(runtime.CODE_ROOT), str(tmp_path)],
        env=env, check=True, capture_output=True, text=True, timeout=60,
    )
    if "OPD_RUNTIME_SKIP" in result.stdout:
        pytest.skip("Optional GPU compiler packages are not installed")
    assert "OPD_RUNTIME_OK" in result.stdout, result.stdout
