"""Bounded CPU scheduling around the pinned LiveCodeBench test runner."""

from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
from functools import partial
import json
import multiprocessing
from multiprocessing.connection import wait as wait_connections
import os
import time
from types import FunctionType


def worker_count(processes=None):
    available = len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else os.cpu_count() or 1
    value = processes if processes is not None else os.environ.get("OPD_LCB_WORKERS", min(16, available))
    count = int(value)
    if count < 1:
        raise ValueError("OPD_LCB_WORKERS / processes must be a positive integer")
    return min(count, available)


def _worker_init():
    os.environ.update(CUDA_VISIBLE_DEVICES="", OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1",
                      MKL_NUM_THREADS="1", NUMEXPR_NUM_THREADS="1")
    from opd.benchmarks.grading import use_bundled_grader

    use_bundled_grader("LiveCodeBench", "lcb_runner")
    # Import once in a fresh CPU worker, before forking isolated test children.
    from lcb_runner.evaluation.testing_util import run_test  # noqa: F401


def _run_tests(sender, receiver, sample, generation, debug, timeout):
    from lcb_runner.evaluation.testing_util import run_test

    receiver.close()
    try:
        sender.send(run_test(sample, test=generation, debug=debug, timeout=timeout))
    finally:
        sender.close()


def check_correctness(sample, generation, timeout, debug=False, *, num_tests):
    """Keep upstream test/time limits; replace its per-answer Manager with a pipe.

    Only dedicated, freshly spawned CPU workers call this in production. Each
    answer still executes in its own disposable process, including the official
    reliability guard and per-test alarms. No generated code runs in the pool.
    """
    context = multiprocessing.get_context("fork")
    receiver, sender = context.Pipe(duplex=False)
    process = context.Process(target=_run_tests,
                              args=(sender, receiver, sample, generation, debug, timeout))
    try:
        process.start()
        sender.close()
        # Identical to the pinned upstream global watchdog; do not shorten it.
        ready = wait_connections([receiver, process.sentinel], timeout=(timeout + 1) * num_tests + 5)
        if not ready:
            raise TimeoutError("LiveCodeBench global test timeout")
        # A result may be available even when the child has already exited.
        if receiver.poll():
            try:
                return receiver.recv()
            except EOFError:
                pass
        process.join(timeout=0)
        raise RuntimeError(f"LiveCodeBench test child exited without a result (exitcode={process.exitcode})")
    finally:
        if process.pid is not None:
            # Reap killed/crashed children too; upstream does not always do so.
            process.join(timeout=0.1)
            if process.is_alive():
                process.kill()
                process.join()
            process.close()
        receiver.close()
        sender.close()


def _grade_one(index, row, timeout):
    from lcb_runner.benchmarks.code_generation import CodeGenerationProblem
    from lcb_runner.evaluation import compute_code_generation_metrics as upstream
    from lcb_runner.lm_styles import LMStyle
    from lcb_runner.utils.extraction_utils import extract_code

    started = time.perf_counter()
    # Decompress private tests in the worker, not in the parent and IPC queue.
    problem = CodeGenerationProblem(**row["reference"])
    sample = problem.get_evaluation_sample()
    num_tests = len(problem.public_test_cases) + len(problem.private_test_cases)
    solution = extract_code(row["response"], LMStyle.OpenAIChat)
    del problem
    prepared = time.perf_counter()
    # Retain upstream's normalization and error-to-failure behavior without
    # mutating its globals or changing the vendored source / source hashes.
    original = upstream.evaluate_generations_by_problem
    evaluate = FunctionType(original.__code__, {
        **original.__globals__, "check_correctness": partial(check_correctness, num_tests=num_tests),
    }, original.__name__, original.__defaults__, original.__closure__)
    results, metadata = evaluate(([solution], sample, False, timeout))
    finished = time.perf_counter()
    result = {"task_id": row["task_id"], "correct": all(value > 0 for value in results[0]),
              "solution": solution, "metadata": [json.dumps(metadata[0])],
              "test_results": results[0], "num_tests": num_tests,
              "timing": {"preparation_seconds": prepared - started,
                         "test_seconds": finished - prepared, "total_seconds": finished - started}}
    return index, result


def grade_livecodebench(records, root, *, processes=None, timeout=6, benchmark="livecodebench"):
    from opd.benchmarks.grading import use_bundled_grader

    use_bundled_grader("LiveCodeBench", "lcb_runner")
    from lcb_runner.evaluation.pass_k_utils import compute_metrics_from_results
    from tqdm import tqdm

    if not isinstance(timeout, int) or timeout < 1:
        raise ValueError("LiveCodeBench timeout must be a positive integer")
    if "fork" not in multiprocessing.get_all_start_methods():
        raise RuntimeError("LiveCodeBench grading requires fork support in its isolated CPU workers")
    started = time.perf_counter()
    total = len(records) if hasattr(records, "__len__") else None
    workers = min(worker_count(processes), total) if total else worker_count(processes)
    window = 2 * workers
    details = []
    seen = set()
    source = iter(records)
    exhausted = False
    input_seconds = 0.0
    print(f"[grade] {benchmark}: {total if total is not None else 'streaming'} questions; "
          f"{workers} CPU workers; public+private tests; {timeout}s per test", flush=True)
    with ProcessPoolExecutor(max_workers=workers, mp_context=multiprocessing.get_context("spawn"),
                             initializer=_worker_init) as pool:
        pending = {}
        last_log = time.monotonic()
        with tqdm(total=total, desc=f"{benchmark} grading", unit="question", mininterval=1) as progress:
            while pending or not exhausted:
                while not exhausted and len(pending) < window:
                    begin = time.perf_counter()
                    try:
                        row = next(source)
                    except StopIteration:
                        exhausted = True
                        progress.total = len(details)
                        break
                    finally:
                        input_seconds += time.perf_counter() - begin
                    task_id = row["task_id"]
                    if task_id in seen:
                        raise ValueError(f"Duplicate LiveCodeBench task ID: {task_id}")
                    seen.add(task_id)
                    index = len(details)
                    details.append(None)
                    # Keep only the fields needed for grading in the IPC queue.
                    pending[pool.submit(_grade_one, index, {key: row[key] for key in
                        ("task_id", "reference", "response")}, timeout)] = task_id
                done, _ = wait(pending, timeout=1, return_when=FIRST_COMPLETED)
                for future in done:
                    pending.pop(future)
                    index, result = future.result()
                    details[index] = result
                    progress.update()
                now = time.monotonic()
                if now - last_log >= 10 or exhausted and not pending:
                    remaining = ", ".join(list(pending.values())[:4])
                    denominator = progress.total if progress.total is not None else "?"
                    print(f"[grade] {benchmark}: completed={progress.n}/{denominator}; "
                          f"elapsed={time.perf_counter()-started:.1f}s; "
                          f"pending examples={remaining or 'none'}", flush=True)
                    last_log = now
    if not details:
        raise ValueError("LiveCodeBench requires nonempty records with unique task IDs")
    metrics = compute_metrics_from_results({i: [row["test_results"]] for i, row in enumerate(details)}, k_list=[1])
    wall = time.perf_counter() - started
    timings = {key: sum(row["timing"][key] for row in details) for key in details[0]["timing"]}
    print(f"[grade] {benchmark}: finished in {wall:.1f}s; "
          f"summed worker preparation={timings['preparation_seconds']:.1f}s, "
          f"tests={timings['test_seconds']:.1f}s", flush=True)
    return {"pass@1": sum(row["correct"] for row in details) / len(details), "official_metrics": metrics,
            "details": details, "grader": "LiveCodeBench official test runner, public+private tests",
            "grading": {"wall_seconds": wall, "workers": workers, "max_in_flight": window,
                        "input_seconds": input_seconds, "worker_seconds_sum": timings,
                        "timeout_seconds": timeout, "test_process_start_method": "fork",
                        "worker_start_method": "spawn"}}
