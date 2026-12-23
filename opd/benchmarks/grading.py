"""Official verifiers, executed separately from the GPU inference process."""

import copy
import importlib.util
import json
from pathlib import Path
import sys

import numpy as np

from opd.runtime import CODE_ROOT


def use_bundled_grader(name, package):
    """Use the repository's pinned source, independent of the asset root."""
    directory = CODE_ROOT / "third_party" / name
    if not (directory / package).is_dir():
        raise FileNotFoundError(f"Bundled {name} source missing: {directory}; restore third_party/ from the repository")
    loaded = sys.modules.get(package)
    if loaded is not None:
        paths = list(loaded.__path__)
        if not paths or any(not Path(path).resolve().is_relative_to(directory) for path in paths):
            raise RuntimeError(f"{package} was already imported from outside {directory}; use a fresh grading process")
    if str(directory) not in sys.path:
        sys.path.insert(0, str(directory))
    return directory


def load_if_evaluator(root):
    # The pinned upstream verifier tries nltk.download() when resources are
    # absent. Fail before importing it in the offline runtime.
    import os
    if os.environ.get("AGENTIC_OPD_OFFLINE") == "1":
        nltk_root = Path(os.environ["NLTK_DATA"])
        for resource in ("tokenizers/punkt", "tokenizers/punkt_tab", "corpora/stopwords",
                         "taggers/averaged_perceptron_tagger_eng"):
            if not (nltk_root / resource).is_dir():
                raise FileNotFoundError(f"Offline NLTK resource missing: {nltk_root / resource}")
    path = use_bundled_grader("IFBench", "ifbench") / "evaluation_lib.py"
    if not path.is_file():
        raise FileNotFoundError(f"Bundled IFBench verifier is missing: {path}; restore third_party/IFBench")
    spec = importlib.util.spec_from_file_location("opd_official_if_evaluation", path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def grade_math(records, *, benchmark="math"):
    from opd.benchmarks.math_grading import grade_math as evaluate

    return evaluate(records, benchmark=benchmark)


def grade_instructions(records, root):
    from langdetect import DetectorFactory

    DetectorFactory.seed = 0
    evaluator = load_if_evaluator(root)
    details = []
    for row in records:
        ref = copy.deepcopy(row["reference"])
        # Some HF parquet releases expand sparse dicts with null-valued keys.
        kwargs = [{k: v for k, v in item.items() if v is not None} for item in ref["kwargs"]]
        inp = evaluator.InputExample(key=ref.get("key", row["task_id"]),
            instruction_id_list=ref["instruction_id_list"], prompt=ref["prompt"], kwargs=kwargs)
        mapping = {ref["prompt"]: row["response"]}
        strict = evaluator.test_instruction_following_strict(copy.deepcopy(inp), mapping)
        loose = evaluator.test_instruction_following_loose(copy.deepcopy(inp), mapping)
        details.append({"task_id": row["task_id"], "instruction_ids": ref["instruction_id_list"],
                        "strict": strict.follow_instruction_list, "loose": loose.follow_instruction_list})
    metrics = {"details": details, "grader": "allenai/IFBench official strict+loose verifiers"}
    for mode in ("strict", "loose"):
        metrics[f"prompt_{mode}"] = float(np.mean([all(row[mode]) for row in details]))
        metrics[f"instruction_{mode}"] = sum(sum(row[mode]) for row in details) / sum(len(row[mode]) for row in details)
    return metrics


def grade_evalplus(records, benchmark, root=None):
    from opd.benchmarks.evalplus_grading import grade_evalplus as evaluate
    from opd.runtime import PROJECT_ROOT

    return evaluate(records, benchmark, PROJECT_ROOT if root is None else root)


def grade_livecodebench(records, root, *, processes=None, timeout=6, benchmark="livecodebench"):
    from opd.benchmarks.lcb_grading import grade_livecodebench as evaluate

    return evaluate(records, root, processes=processes, timeout=timeout, benchmark=benchmark)


def grade(benchmark, records, root):
    if benchmark.startswith("livecodebench_"):
        # LCB accepts a stream: its large embedded tests need not all be resident.
        # Its scheduler validates nonempty input and task-ID uniqueness.
        return grade_livecodebench(records, root, benchmark=benchmark)
    if not records or len({row["task_id"] for row in records}) != len(records):
        raise ValueError("Grading requires one generated answer per unique task")
    if benchmark in {"ifeval", "ifbench"}:
        return grade_instructions(records, root)
    if benchmark in {"humaneval_plus", "mbpp_plus"}:
        return grade_evalplus(records, benchmark, root)
    return grade_math(records, benchmark=benchmark)
