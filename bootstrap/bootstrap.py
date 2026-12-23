#!/usr/bin/env python3
"""Reproduce an independent environment and verified local assets without conda registration."""
import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time

BOOTSTRAP_ROOT = Path(__file__).resolve().parent
CODE_ROOT = BOOTSTRAP_ROOT.parent
ROOT = CODE_ROOT.parent
ENVIRONMENT = ROOT / "conda-envs" / "mopd_eval"
ARCHIVE = ROOT / "conda-envs-pack/mopd_eval.tar.gz"
ARCHIVE_MANIFEST = ARCHIVE.parent / "manifest.json"
STATUS = BOOTSTRAP_ROOT / "status.json"
STATE = {"pid": os.getpid(), "phase": "starting", "started_at_utc": None, "completed_assets": []}


def now():
    return datetime.now(timezone.utc).isoformat()


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n")
    temporary.replace(path)


def log(message):
    print(f"[{now()}] {message}", flush=True)


def phase(name, **extra):
    STATE.update(phase=name, updated_at_utc=now(), **extra)
    write_json(STATUS, STATE)
    log(name)


def sha256(path):
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def run(command, **kwargs):
    argv = [str(value) for value in command]
    log("exec " + " ".join(argv))
    process = subprocess.Popen(argv, **kwargs)
    STATE["child_process"] = {"pid": process.pid, "command": argv, "started_at_utc": now()}
    write_json(STATUS, STATE)
    log(f"child PID {process.pid}")
    returncode = process.wait()
    STATE["child_process"].update(returncode=returncode, completed_at_utc=now())
    write_json(STATUS, STATE)
    if returncode:
        raise subprocess.CalledProcessError(returncode, argv)
    return subprocess.CompletedProcess(argv, returncode)


def contained(path):
    if ROOT not in path.resolve().parents:
        raise ValueError(f"Refusing a destination outside the project: {path}")


def create_environment():
    import platform
    archive_metadata = json.loads(ARCHIVE_MANIFEST.read_text())
    expected_hash = archive_metadata["sha256"]
    if archive_metadata["archive"] != ARCHIVE.name:
        raise RuntimeError("Offline archive name does not match its manifest")
    if (archive_metadata["system"], archive_metadata["machine"]) != (platform.system(), platform.machine()):
        raise RuntimeError("Offline environment requires the same OS and CPU architecture as the export")
    marker = ENVIRONMENT / ".mopd_eval-environment.json"
    if marker.exists():
        prior = json.loads(marker.read_text())
        if prior.get("archive_sha256") != expected_hash or prior.get("prefix") != str(ENVIRONMENT):
            raise RuntimeError("Existing environment belongs to a different archive or prefix; unpack into a fresh prefix")
        phase("environment_already_created")
        return
    if ENVIRONMENT.exists() and any(ENVIRONMENT.iterdir()):
        raise RuntimeError(f"Nonempty unverified prefix found; inspect before rerunning: {ENVIRONMENT}")
    phase("verify_environment_archive", source=str(ARCHIVE))
    actual_hash = sha256(ARCHIVE)
    if actual_hash != expected_hash or ARCHIVE.stat().st_size != archive_metadata["bytes"]:
        raise RuntimeError(f"Archive checksum mismatch: {actual_hash}")
    write_json(BOOTSTRAP_ROOT / "archive_verification.json", {
        "source": str(ARCHIVE), "bytes": ARCHIVE.stat().st_size,
        "expected_sha256": expected_hash, "actual_sha256": actual_hash,
        "verified_at_utc": now(),
    })
    ENVIRONMENT.mkdir(parents=True, exist_ok=True)
    phase("extract_environment", prefix=str(ENVIRONMENT))
    run(["tar", "--extract", "--gzip", "--file", ARCHIVE, "--directory", ENVIRONMENT,
         "--no-same-owner"])
    outside = []
    for current, directories, files in os.walk(ENVIRONMENT):
        for name in directories + files:
            path = Path(current) / name
            if path.is_symlink() and ENVIRONMENT not in path.resolve().parents and path.resolve() != ENVIRONMENT:
                outside.append(str(path))
    if outside:
        raise RuntimeError(f"Environment symlinks point outside prefix: {outside[:10]}")
    phase("relocate_environment")
    environment = dict(os.environ, PYTHONPATH="", PYTHONDONTWRITEBYTECODE="1")
    run([ENVIRONMENT / "bin/python", "-B", ENVIRONMENT / "bin/conda-unpack"], env=environment)
    write_json(marker, {
        "archive_source": str(ARCHIVE), "archive_sha256": actual_hash,
        "created_at_utc": now(), "prefix": str(ENVIRONMENT),
        "creation_method": "conda-pack archive extraction and conda-unpack; no conda create or registration",
    })
    phase("environment_created")


def report_environment():
    phase("validate_environment_cpu_imports")
    # skyrl_gym's packaged compatibility entry point imports agent_system from
    # the project. Only the NEW source tree is made available here.
    environment = dict(os.environ, CUDA_VISIBLE_DEVICES="", PYTHONPATH=str(CODE_ROOT), PYTHONDONTWRITEBYTECODE="1")
    # Import-only subprocess. Models and GPU allocations are owned by the main task.
    run([ENVIRONMENT / "bin/python", "-B", BOOTSTRAP_ROOT / "environment_report.py"], env=environment)


def create_toolchain():
    metadata_path = ROOT / "conda-envs-pack/cuda-toolkit.manifest.json"
    metadata = json.loads(metadata_path.read_text())
    if metadata["archive"] != "cuda-toolkit.tar.gz":
        raise RuntimeError("Unexpected CUDA Toolkit archive name")
    archive = metadata_path.parent / metadata["archive"]
    target = ROOT / "conda-envs/cuda-toolkit"
    marker = target / ".mopd_eval-toolchain.json"
    if marker.is_file():
        if json.loads(marker.read_text())["archive_sha256"] != metadata["sha256"]:
            raise RuntimeError("Existing CUDA Toolkit belongs to another archive")
        return
    if target.exists() and any(target.iterdir()):
        raise RuntimeError(f"Partial/unverified CUDA Toolkit: {target}")
    phase("verify_cuda_toolkit_archive")
    if archive.stat().st_size != metadata["bytes"] or sha256(archive) != metadata["sha256"]:
        raise RuntimeError("CUDA Toolkit archive checksum mismatch")
    target.mkdir(parents=True, exist_ok=True)
    run(["tar", "-xzf", archive, "-C", target, "--no-same-owner"])
    for path in target.rglob("*"):
        if path.is_symlink() and not path.resolve().is_relative_to(target):
            raise RuntimeError(f"CUDA Toolkit symlink escapes its prefix: {path}")
    run([target / "bin/nvcc", "--version"])
    write_json(marker, {"archive_sha256": metadata["sha256"]})


def verify_assets():
    from portable_assets import verify_manifest
    phase("verify_portable_assets")
    reports = [verify_manifest(ROOT / name) for name in ("data", "models")]
    report_assets()
    return reports


def report_assets(webshop=None):
    if webshop is None:
        from webshop_assets import verify_webshop
        webshop = verify_webshop(ROOT)
    write_json(BOOTSTRAP_ROOT / "webshop_report.json", webshop)
    phase("report_asset_identities")
    environment = dict(os.environ, CUDA_VISIBLE_DEVICES="", PYTHONPATH="", PYTHONDONTWRITEBYTECODE="1")
    run([ENVIRONMENT / "bin/python", "-B", BOOTSTRAP_ROOT / "data_report.py"], env=environment)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("phase", choices=("all", "environment", "assets", "report", "check"), nargs="?", default="all")
    args = parser.parse_args()
    STATE["started_at_utc"] = now()
    (BOOTSTRAP_ROOT / "bootstrap.pid").write_text(str(os.getpid()) + "\n")
    phase("starting", command_phase=args.phase)
    try:
        if args.phase in ("all", "environment", "check"):
            create_environment()
            create_toolchain()
            report_environment()
        if args.phase in ("all", "assets", "check"):
            reports = verify_assets()
            if args.phase in ("all", "check"):
                run([ENVIRONMENT / "bin/python", "-B", CODE_ROOT / "scripts/check_runtime_assets.py"])
                write_json(ROOT / "setup_report.json", {"ok": True, "project_root": str(ROOT),
                    "assets": reports, "archive_manifest_sha256": sha256(ARCHIVE_MANIFEST),
                    "toolchain_manifest_sha256": sha256(ROOT / "conda-envs-pack/cuda-toolkit.manifest.json")})
        if args.phase == "report":
            report_environment()
            report_assets()
        phase("complete", completed_at_utc=now(), free_disk_bytes=shutil.disk_usage(ROOT).free)
    except Exception as exc:
        phase("failed", error=f"{type(exc).__name__}: {exc}")
        raise


if __name__ == "__main__":
    main()
