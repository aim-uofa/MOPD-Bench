#!/usr/bin/env python3
"""Explicitly snapshot reviewed data/models; setup only verifies these inventories."""
import argparse
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "bootstrap"))
from portable_assets import write_manifest

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project-root", type=Path, default=Path(__file__).resolve().parents[2])
    args = parser.parse_args()
    for name in ("data", "models"):
        print(json.dumps(write_manifest(args.project_root / name)), flush=True)
