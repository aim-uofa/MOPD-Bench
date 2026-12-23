"""Sequential models in one job, retaining only CPU evaluation environments."""

from contextlib import contextmanager
import copy
import os
from pathlib import Path
import subprocess
import sys
import time

from opd.benchmarks.catalog import expand_benchmarks
from opd.models import resolve_model
from opd.runtime import configure_mopd_outputs, configure_paths


@contextmanager
def model_console(path):
    """Capture Python, native and child-process output in the active model log."""
    path.parent.mkdir(parents=True, exist_ok=True)
    sys.stdout.flush()
    sys.stderr.flush()
    saved = (os.dup(1), os.dup(2))
    tee = None
    try:
        tee = subprocess.Popen(["tee", "-a", "--", str(path)], stdin=subprocess.PIPE, start_new_session=True)
        os.dup2(tee.stdin.fileno(), 1)
        os.dup2(tee.stdin.fileno(), 2)
        yield
    finally:
        sys.stdout.flush()
        sys.stderr.flush()
        for fd, original in zip((1, 2), saved):
            os.dup2(original, fd)
            os.close(original)
        if tee is not None:
            tee.stdin.close()
            try:
                code = tee.wait(timeout=30)
            except subprocess.TimeoutExpired:
                tee.terminate()
                tee.wait(timeout=10)
                raise RuntimeError(f"Model log writer did not exit: {path}")
            if code:
                raise RuntimeError(f"Model log writer failed ({code}): {path}")


def resolve_jobs(args):
    jobs, paths = [], []
    for model_path, benchmarks, name in args.job:
        selected = copy.deepcopy(args)
        selected.command, selected.model = "eval", str(resolve_model(model_path, require=True))
        selected.benchmarks = expand_benchmarks(benchmarks)
        selected.run_name, selected.output_dir = name, None
        # A disposable Ray actor also isolates vLLM/CUDA for one-GPU batches.
        selected.force_ray_backend = True
        if args.sync_dir:
            # Output names differ across ranks; job order is shared across hosts.
            selected.sync_dir = str(Path(args.sync_dir) / f"job_{len(jobs)}")
        del selected.job
        log = configure_mopd_outputs(selected)
        output = Path(selected.output_dir)
        if output.exists():
            raise FileExistsError(f"Evaluation results already exist: {output}")
        for previous in paths:
            if output == previous or output.is_relative_to(previous) or previous.is_relative_to(output):
                raise ValueError("Batch model result directories must be distinct and not nested")
        paths.append(output)
        jobs.append((selected, log))
    return jobs


def run_batch(args):
    from opd.benchmarks.eval_runner import EvaluationJob, run, write_json

    configure_paths(args.project_root)
    configure_mopd_outputs(args)
    jobs = resolve_jobs(args)
    output = Path(args.output_dir)
    for selected, _ in jobs:
        target = Path(selected.output_dir)
        if target == output or target.is_relative_to(output) or output.is_relative_to(target):
            raise ValueError("Batch report and model result directories must not overlap")
    output.mkdir(parents=True, exist_ok=False)
    write_json(output / "config.json", vars(args))
    report = [{"run_name": a.run_name, "model": a.model, "benchmarks": a.benchmarks,
               "output_dir": a.output_dir, "console_log": str(log), "status": "pending"} for a, log in jobs]
    started, failure, cleanup_errors = time.perf_counter(), None, []
    job = EvaluationJob(args, [(a, a.benchmarks) for a, _ in jobs], batch=True)
    write_json(output / "status.json", {"status": "running", "runs": report})
    try:
        job.start()
        for (selected, log), row in zip(jobs, report):
            row["status"] = "running"
            write_json(output / "status.json", {"status": "running", "runs": report})
            try:
                with model_console(log):
                    print(f"Batch model: {selected.run_name}; console log: {log}", flush=True)
                    run(selected, selected.benchmarks, selected.model, job=job)
            except BaseException:
                row["status"] = "failed"
                raise
            row["status"] = "completed"
    except BaseException as error:
        failure = f"{type(error).__name__}: {error}"
        raise
    finally:
        try:
            job.close()
        except Exception as error:
            cleanup_errors.append(str(error))
        write_json(output / "status.json", {"status": "failed" if failure or cleanup_errors else "completed",
            "error": failure, "cleanup_errors": cleanup_errors, "runs": report,
            "seconds": time.perf_counter() - started})
        if cleanup_errors and not failure:
            raise RuntimeError(f"Batch evaluation cleanup failed: {cleanup_errors}")
    return output
