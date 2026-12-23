#!/usr/bin/env python3
"""Verify bundled official graders without Git, network access or model loading."""

import hashlib
import json
from pathlib import Path


def verify():
    root = Path(__file__).resolve().parents[1] / "third_party"
    manifest = json.loads((root / "manifest.json").read_text())
    summary = {}
    for name, entry in manifest["repositories"].items():
        directory = root / name
        for relative, expected in entry["files_sha256"].items():
            path = directory / relative
            if not path.resolve().is_relative_to(directory) or path.is_symlink():
                raise ValueError(f"Invalid bundled source path: {path}")
            actual = hashlib.sha256(path.read_bytes()).hexdigest()
            if actual != expected:
                raise ValueError(f"Bundled source checksum mismatch: {path}")
        summary[name] = {"commit": entry["commit"], "files": len(entry["files_sha256"]), "ok": True}
    return summary


if __name__ == "__main__":
    print(json.dumps(verify(), indent=2))
