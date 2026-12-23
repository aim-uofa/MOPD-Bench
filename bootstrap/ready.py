"""Cheap startup check; a fresh copy receives a full offline setup."""
import hashlib
import json
from pathlib import Path


def ready(root):
    try:
        report = json.loads((root / "setup_report.json").read_text())
        if not report.get("ok") or report.get("project_root") != str(root):
            return False
        prefix = root / "conda-envs/mopd_eval"
        marker = json.loads((prefix / ".mopd_eval-environment.json").read_text())
        archive = root / "conda-envs-pack/manifest.json"
        if marker.get("prefix") != str(prefix) or not (prefix / "bin/python").is_file():
            return False
        if marker.get("archive_sha256") != json.loads(archive.read_text())["sha256"]:
            return False
        if hashlib.sha256(archive.read_bytes()).hexdigest() != report["archive_manifest_sha256"]:
            return False
        toolkit = root / "conda-envs-pack/cuda-toolkit.manifest.json"
        toolchain = root / "conda-envs/cuda-toolkit"
        if hashlib.sha256(toolkit.read_bytes()).hexdigest() != report["toolchain_manifest_sha256"]:
            return False
        if not (toolchain / "bin/nvcc").is_file() or json.loads(
            (toolchain / ".mopd_eval-toolchain.json").read_text()
        )["archive_sha256"] != json.loads(toolkit.read_text())["sha256"]:
            return False
        return all(hashlib.sha256((root / row["asset_root"] / "manifest.json").read_bytes()).hexdigest()
                   == row["manifest_sha256"] for row in report["assets"]) and len(report["assets"]) == 2
    except (OSError, ValueError, KeyError, TypeError):
        return False


if __name__ == "__main__":
    raise SystemExit(0 if ready(Path(__file__).resolve().parents[2]) else 1)
