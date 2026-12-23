#!/usr/bin/env python3
"""CPU-only offline checks against the actual runtime loaders and graders."""
import importlib.metadata
import json
import os
from pathlib import Path
import runpy
import shutil
import subprocess

from opd.runtime import CODE_ROOT, configure_paths


def check(root):
    root = configure_paths(root)
    env_prefix = Path(os.environ.get("AGENTIC_OPD_ENV", root / "conda-envs/mopd_eval"))
    nvcc = next(
        (p for p in (root / "conda-envs/cuda-toolkit/bin/nvcc", env_prefix / "bin/nvcc") if p.is_file()),
        Path(shutil.which("nvcc") or (env_prefix / "bin/nvcc")),
    )
    subprocess.run([str(nvcc), "--version"], check=True, capture_output=True)
    for compiler in ("gcc", "g++"):
        if shutil.which(compiler) is None:
            raise RuntimeError(f"System prerequisite missing: {compiler}")
    versions = {name: importlib.metadata.version(name) for name in
                ("math-verify", "evalplus", "datasets", "pyarrow", "nltk", "tree-sitter", "pebble")}
    if versions["evalplus"] != "0.3.1" or versions["math-verify"] != "0.9.0":
        raise RuntimeError(f"Unexpected grader versions: {versions}")
    vendor = runpy.run_path(str(CODE_ROOT / "scripts/verify_vendored.py"))["verify"]()
    from evalplus.data import get_human_eval_plus, get_mbpp_plus
    from evalplus.data.humaneval import _ready_human_eval_plus_path
    from evalplus.data.mbpp import _ready_mbpp_plus_path
    paths = [_ready_human_eval_plus_path(), _ready_mbpp_plus_path()]
    if not all(Path(path).is_relative_to(root / "data/evalplus") for path in paths):
        raise RuntimeError(f"EvalPlus is not reading portable data: {paths}")
    counts = {"humaneval_plus": len(get_human_eval_plus()), "mbpp_plus": len(get_mbpp_plus())}
    if counts != {"humaneval_plus": 164, "mbpp_plus": 378}:
        raise RuntimeError(f"Incomplete EvalPlus data: {counts}")
    import nltk
    for name in ("tokenizers/punkt", "tokenizers/punkt_tab", "corpora/stopwords", "taggers/averaged_perceptron_tagger_eng"):
        if not Path(str(nltk.data.find(name))).is_relative_to(root / "data/nltk"):
            raise RuntimeError(f"NLTK resolved outside the data bundle: {name}")
    from opd.benchmarks.assets import validate_benchmark_assets
    for name in ("alfworld", "webshop", "searchqa"):
        validate_benchmark_assets(name, root)
    from datasets import load_from_disk
    corpus = load_from_disk(str(root / "data/searchR1/corpus_arrow"), keep_in_memory=False)
    if len(corpus) != 21015324 or corpus.column_names != ["id", "contents"]:
        raise RuntimeError("Wikipedia corpus count/schema mismatch")
    import pyarrow.parquet as pq
    expected = {"train": {"math": 17917, "code": 20822, "instruction_following": 95373},
                "eval": {"gsm8k": 1319, "math500": 500, "aime24": 30, "aime25": 30, "hmmt25": 30,
                         "humaneval_plus": 164, "mbpp_plus": 378, "livecodebench_v5": 880,
                         "livecodebench_v6": 1055, "ifeval": 541, "ifbench": 300, "searchqa": 3125}}
    for split, datasets in expected.items():
        for name, count in datasets.items():
            path = root / "data/mopd" / split / f"{name}.parquet"
            if pq.read_metadata(path).num_rows != count or not path.with_suffix(".manifest.json").is_file():
                raise RuntimeError(f"Incomplete prepared dataset: {path}")
    return {"ok": True, "versions": versions, "vendored_graders": vendor,
            "evalplus_counts": counts, "corpus_rows": len(corpus), "network_required": False,
            "gpu_tasks_started": False}


if __name__ == "__main__":
    from opd.runtime import PROJECT_ROOT
    print(json.dumps(check(PROJECT_ROOT), indent=2))
