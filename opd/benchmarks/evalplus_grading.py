"""Parallel, instrumented EvalPlus grading with reusable reference outputs."""

from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
import hashlib
from importlib.metadata import version
import inspect
import json
import multiprocessing
import os
from pathlib import Path
import pickle
import platform
import sys
import tempfile
import time

from filelock import FileLock

from opd.benchmarks.code_extraction import sanitize


def worker_count():
    available = len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else os.cpu_count() or 1
    value = os.environ.get("OPD_EVALPLUS_WORKERS")
    count = int(value) if value is not None else min(4, available)
    if count < 1:
        raise ValueError("OPD_EVALPLUS_WORKERS must be a positive integer")
    return min(count, available)


def _worker_init():
    os.environ.update(CUDA_VISIBLE_DEVICES="", OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1",
                      MKL_NUM_THREADS="1", NUMEXPR_NUM_THREADS="1")
    # Each worker starts in a fresh CPU interpreter. EvalPlus itself launches
    # one isolated test process per suite; fork avoids importing Python/numpy
    # for every individual problem. Never change the parent process's method.
    if "fork" in multiprocessing.get_all_start_methods():
        multiprocessing.set_start_method("fork", force=True)


def _namespace(dataset_hash):
    from evalplus.gen.util import trusted_exec
    from evalplus.eval import _special_oracle

    cpu = platform.processor()
    cpuinfo = Path("/proc/cpuinfo")
    if cpuinfo.exists():
        cpu = next((s.split(":", 1)[1].strip() for s in cpuinfo.read_text().splitlines()
                    if s.startswith("model name")), cpu)
    # Reference runtimes influence test limits, so do not reuse calibration
    # across different Python/CPU versions when migrating this project.
    identity = ["reference-cache-v1", dataset_hash, version("evalplus"), sys.version,
                platform.machine(), cpu, inspect.getsource(trusted_exec), inspect.getsource(_special_oracle)]
    return hashlib.sha256(json.dumps(identity).encode()).hexdigest()


def _valid_reference(value, problem):
    import math

    if not isinstance(value, dict):
        return False
    for suite in ("base", "plus"):
        outputs, times = value.get(suite), value.get(suite + "_time")
        if not isinstance(outputs, list) or not isinstance(times, list):
            return False
        if len(outputs) != len(problem[suite + "_input"]) or len(times) != len(outputs):
            return False
        if not all(isinstance(t, (int, float)) and math.isfinite(t) and t >= 0 for t in times):
            return False
    return True


def reference_outputs(problem, dataset, directory):
    from evalplus.gen.util import trusted_exec
    from evalplus.eval._special_oracle import MBPP_OUTPUT_NOT_NONE_TASKS

    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / (hashlib.sha256(problem["task_id"].encode()).hexdigest() + ".pkl")
    with FileLock(str(path) + ".lock"):
        if path.exists():
            try:
                digest, payload = path.read_bytes().split(b"\n", 1)
                if hashlib.sha256(payload).hexdigest().encode() == digest:
                    value = pickle.loads(payload)
                    if _valid_reference(value, problem):
                        return value, True
            except (ValueError, EOFError, pickle.UnpicklingError, AttributeError, TypeError):
                pass
        value = {}
        for suite in ("base", "plus"):
            value[suite], value[suite + "_time"] = trusted_exec(
                problem["prompt"] + problem["canonical_solution"], problem[suite + "_input"],
                problem["entry_point"], record_time=True,
                output_not_none=dataset == "mbpp" and problem["entry_point"] in MBPP_OUTPUT_NOT_NONE_TASKS)
        payload = pickle.dumps(value, protocol=pickle.HIGHEST_PROTOCOL)
        temporary = None
        try:
            with tempfile.NamedTemporaryFile(dir=directory, prefix=path.name, suffix=".tmp", delete=False) as f:
                temporary = f.name
                f.write(hashlib.sha256(payload).hexdigest().encode() + b"\n" + payload)
            os.replace(temporary, path)
        finally:
            if temporary and os.path.exists(temporary):
                os.unlink(temporary)
        return value, False


def _grade_one(index, row, problem, dataset, directory):
    from evalplus.eval import PASS, untrusted_check

    started = time.perf_counter()
    solution = sanitize(row["response"], entrypoint=problem["entry_point"])
    extracted = time.perf_counter()
    oracle, cache_hit = reference_outputs(problem, dataset, directory)
    referenced = time.perf_counter()
    result = {"task_id": row["task_id"], "solution": solution}
    timing = {"extraction_seconds": extracted - started, "reference_seconds": referenced - extracted}
    for suite in ("base", "plus"):
        begin = time.perf_counter()
        status, checks = untrusted_check(
            dataset, solution, problem[suite + "_input"], problem["entry_point"],
            expected=oracle[suite], atol=problem["atol"], ref_time=oracle[suite + "_time"], fast_check=False)
        result[suite] = status == PASS
        result[suite + "_tests"] = len(checks)
        result[suite + "_status"] = status
        timing[suite + "_seconds"] = time.perf_counter() - begin
    result["correct"] = result["base"] and result["plus"]
    result["timing"] = {**timing, "total_seconds": time.perf_counter() - started}
    result["reference_cache_hit"] = cache_hit
    return index, result


def grade_evalplus(records, benchmark, root):
    from evalplus.data import get_human_eval_plus, get_human_eval_plus_hash, get_mbpp_plus, get_mbpp_plus_hash
    from tqdm import tqdm

    if version("evalplus") != "0.3.1":
        raise RuntimeError("This grader is validated against evalplus==0.3.1; install the pinned version")
    started = time.perf_counter()
    dataset = "humaneval" if benchmark == "humaneval_plus" else "mbpp"
    problems = get_human_eval_plus() if dataset == "humaneval" else get_mbpp_plus()
    dataset_hash = get_human_eval_plus_hash() if dataset == "humaneval" else get_mbpp_plus_hash()
    directory = Path(root) / "cache/evalplus-grading/references" / _namespace(dataset_hash)
    workers = min(worker_count(), len(records))
    if not records or len({r["task_id"] for r in records}) != len(records):
        raise ValueError("EvalPlus requires nonempty records with unique task IDs")
    if any(row["task_id"] not in problems for row in records):
        raise ValueError("Unknown EvalPlus task ID")
    details = [None] * len(records)
    print(f"[grade] {benchmark}: {len(records)} questions; {workers} CPU workers; full base+plus tests", flush=True)
    # Spawn prevents importing any CUDA state from the evaluation process.
    with ProcessPoolExecutor(max_workers=workers, mp_context=multiprocessing.get_context("spawn"),
                             initializer=_worker_init) as pool:
        pending = {pool.submit(_grade_one, i, row, problems[row["task_id"]], dataset, str(directory)): row["task_id"]
                   for i, row in enumerate(records)}
        last_log = time.monotonic()
        with tqdm(total=len(records), desc=f"{benchmark} grading", unit="question", mininterval=1) as progress:
            while pending:
                done, _ = wait(pending, timeout=1, return_when=FIRST_COMPLETED)
                for future in done:
                    pending.pop(future)
                    index, result = future.result()
                    details[index] = result
                    progress.update()
                now = time.monotonic()
                if now - last_log >= 10 or not pending:
                    remaining = ", ".join(list(pending.values())[:4])
                    print(f"[grade] {benchmark}: completed={progress.n}/{len(records)}; "
                          f"elapsed={time.perf_counter()-started:.1f}s; pending examples={remaining or 'none'}", flush=True)
                    last_log = now
    wall = time.perf_counter() - started
    timings = {key: sum(row["timing"][key] for row in details) for key in details[0]["timing"]}
    hits = sum(row["reference_cache_hit"] for row in details)
    print(f"[grade] {benchmark}: finished in {wall:.1f}s; reference cache hits={hits}/{len(records)}; "
          f"summed worker extraction={timings['extraction_seconds']:.1f}s, "
          f"reference={timings['reference_seconds']:.1f}s, "
          f"tests={timings['base_seconds']+timings['plus_seconds']:.1f}s", flush=True)
    return {"pass@1": sum(row["correct"] for row in details) / len(details),
            "base_pass@1": sum(row["base"] for row in details) / len(details),
            "details": details, "grader": "evalplus==0.3.1, full base+plus tests",
            "grading": {"wall_seconds": wall, "workers": workers, "reference_cache_hits": hits,
                        "worker_seconds_sum": timings, "reference_cache_dir": str(directory),
                        "extraction": "EvalPlus longest-valid-interval, pruned search v1"}}
