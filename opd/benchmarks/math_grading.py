"""Adaptive CPU scheduling without changing Math-Verify's extraction rules."""

from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
from importlib.metadata import version
import logging
import multiprocessing
import os
import time


TIMEOUT_SECONDS = 5
SERIAL_BUDGET_SECONDS = 5


def worker_count():
    available = len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else os.cpu_count() or 1
    count = int(os.environ.get("OPD_MATH_WORKERS", min(8, available)))
    if count < 1:
        raise ValueError("OPD_MATH_WORKERS must be a positive integer")
    return min(count, available)


def _worker_init():
    os.environ.update(CUDA_VISIBLE_DEVICES="", OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1",
                      MKL_NUM_THREADS="1", NUMEXPR_NUM_THREADS="1")
    import math_verify  # noqa: F401 -- import once in the fresh CPU worker


def _parallel_hint(row):
    # Scheduling hint only. NEVER crop, deduplicate or otherwise edit answers.
    # Repeated boxed answers triggered most slow parses in the saved runs.
    text = row["response"]
    return len(text) > 16384 and text.count("\\boxed") >= 32


class _TimeoutDiagnostics(logging.Filter):
    def __init__(self, task_id):
        super().__init__()
        self.task_id = task_id
        self.phase = "gold_parse"
        self.counts = {key: 0 for key in ("gold_parse", "prediction_parse", "verification")}

    def filter(self, record):
        message = record.getMessage()
        if message.startswith(("Timeout during parsing:", "Timeout during comparison")):
            self.counts[self.phase] += 1
            # Upstream prints the entire response on a timeout (often 32K
            # tokens). Keep a short diagnostic; the original stays in JSONL.
            record.msg = f"[grade] {self.task_id}: {self.phase} timed out ({TIMEOUT_SECONDS}s limit)"
            record.args = ()
        return True


def _grade_one(index, row):
    from math_verify import parse, verify, ExprExtractionConfig, LatexExtractionConfig

    started = time.perf_counter()
    diagnostics = _TimeoutDiagnostics(row["task_id"])
    loggers = [logging.getLogger(name) for name in ("math_verify.parser", "math_verify.grader")]
    for logger in loggers:
        logger.addFilter(diagnostics)
    try:
        gold = str(row["reference"]["answer"])
        if "####" in gold:
            gold = gold.rsplit("####", 1)[1].strip().replace(",", "")
        parsed_gold = parse("\\boxed{" + gold + "}",
                            extraction_config=[LatexExtractionConfig(), ExprExtractionConfig()],
                            parsing_timeout=TIMEOUT_SECONDS)
        if not parsed_gold:
            raise ValueError(f"Cannot parse benchmark reference for {row['task_id']}: {gold}")
        referenced = time.perf_counter()
        diagnostics.phase = "prediction_parse"
        prediction = parse(row["response"], extraction_config=[LatexExtractionConfig(), ExprExtractionConfig()],
                           parsing_timeout=TIMEOUT_SECONDS)
        extracted = time.perf_counter()
        diagnostics.phase = "verification"
        correct = bool(verify(parsed_gold, prediction, timeout_seconds=TIMEOUT_SECONDS))
        finished = time.perf_counter()
    finally:
        for logger in loggers:
            logger.removeFilter(diagnostics)
    return index, {"task_id": row["task_id"], "correct": correct,
                   "prediction_parsed": bool(prediction), "timeouts": diagnostics.counts,
                   "timing": {"gold_parse_seconds": referenced - started,
                              "prediction_parse_seconds": extracted - referenced,
                              "verification_seconds": finished - extracted,
                              "total_seconds": finished - started}}


def _parallel_results(jobs, workers):
    # Process main threads retain signal.alarm-based official timeouts. Threads
    # cannot safely replace these workers. Spawn avoids inherited CUDA state.
    with ProcessPoolExecutor(max_workers=workers, mp_context=multiprocessing.get_context("spawn"),
                             initializer=_worker_init) as pool:
        # Start likely slow answers first so they do not become a serial tail.
        jobs = sorted(jobs, key=lambda job: (_parallel_hint(job[1]), len(job[1]["response"])), reverse=True)
        pending = {pool.submit(_grade_one, index, {
            "task_id": row["task_id"], "response": row["response"],
            "reference": {"answer": row["reference"]["answer"]},
        }): row["task_id"] for index, row in jobs}
        while pending:
            done, _ = wait(pending, timeout=1, return_when=FIRST_COMPLETED)
            if not done:
                yield None
            for future in done:
                pending.pop(future)
                yield future.result()


def grade_math(records, *, benchmark="math"):
    from tqdm import tqdm

    started = time.perf_counter()
    if version("math-verify") != "0.9.0":
        raise RuntimeError("This grader is validated against math-verify==0.9.0; install the pinned version")
    if not records or len({row["task_id"] for row in records}) != len(records):
        raise ValueError("Math grading requires nonempty records with unique task IDs")
    capacity = min(worker_count(), len(records))
    explicit = "OPD_MATH_WORKERS" in os.environ
    parallel = capacity > 1 and (explicit or any(_parallel_hint(row) for row in records))
    strategy = "explicit" if explicit else "repetitive_answers" if parallel else "serial_fast_path"
    # Import before the serial budget starts; imports are not evidence of slow
    # answers. Include them in grading.wall_seconds nevertheless.
    import math_verify  # noqa: F401

    details = [None] * len(records)
    used_workers = capacity if parallel else 1
    print(f"[grade] {benchmark}: {len(records)} questions; {used_workers} CPU workers; "
          f"strategy={strategy}; parsing/comparison limits={TIMEOUT_SECONDS}s", flush=True)
    last_log = time.monotonic()
    with tqdm(total=len(records), desc=f"{benchmark} grading", unit="question", mininterval=1) as progress:
        def consume(item):
            nonlocal last_log
            if item is not None:
                index, result = item
                details[index] = result
                progress.update()
            now = time.monotonic()
            if now - last_log >= 10 or progress.n == len(records):
                print(f"[grade] {benchmark}: completed={progress.n}/{len(records)}; "
                      f"elapsed={time.perf_counter()-started:.1f}s", flush=True)
                last_log = now

        next_index = 0
        if not parallel:
            serial_started = time.perf_counter()
            for index, row in enumerate(records):
                consume(_grade_one(index, row))
                next_index = index + 1
                if (not explicit and capacity > 1 and len(records) - next_index > 1
                        and time.perf_counter() - serial_started >= SERIAL_BUDGET_SECONDS):
                    parallel, strategy = True, "serial_budget_exceeded"
                    break
        if parallel:
            used_workers = min(capacity, len(records) - next_index)
            print(f"[grade] {benchmark}: {len(records)-next_index} remaining questions; "
                  f"{used_workers} CPU workers; strategy={strategy}", flush=True)
            for item in _parallel_results(enumerate(records[next_index:], start=next_index), used_workers):
                consume(item)
    timings = {key: sum(row["timing"][key] for row in details) for key in details[0]["timing"]}
    timeouts = {key: sum(row["timeouts"][key] for row in details) for key in details[0]["timeouts"]}
    wall = time.perf_counter() - started
    print(f"[grade] {benchmark}: finished in {wall:.1f}s; "
          f"prediction parse timeouts={timeouts['prediction_parse']}; "
          f"comparison timeouts={timeouts['verification']}", flush=True)
    return {"accuracy": sum(row["correct"] for row in details) / len(details), "details": details,
            "grader": "math-verify==0.9.0",
            "grading": {"wall_seconds": wall, "workers": used_workers, "strategy": strategy,
                        "parsing_timeout_seconds": TIMEOUT_SECONDS, "comparison_timeout_seconds": TIMEOUT_SECONDS,
                        "worker_seconds_sum": timings, "timeouts": timeouts}}
