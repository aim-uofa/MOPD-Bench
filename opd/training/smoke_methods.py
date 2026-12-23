"""Sequential seven-step checks for all OPD/MOPD methods, with timing/failure reports.

This supervisor uses only the standard library; training runs in the ordinary
mopd.sh environment. It never deletes checkpoints or launches validation.
"""

import argparse
import csv
from datetime import datetime
import json
import math
import os
from pathlib import Path
import re
import shlex
import signal
import subprocess
import time
from zoneinfo import ZoneInfo

CODE_ROOT = Path(__file__).resolve().parents[2]
PROJECT_ROOT = CODE_ROOT.parent
# Keep the supervisor stdlib-only; a registry coverage test guards this list.
METHODS = (
    "vanilla_opd_sampled_token", "vanilla_opd_student_topk",
    "vanilla_opd_teacher_topk",
    "exopd", "eopd", "aopd", "vopd",
    "latent_mopd", "mopd_router", "trust_mopd",
)
REFERENCE_METHODS = frozenset({"exopd", "mopd_router", "trust_mopd"})
DOMAINS = ("math", "code", "instruction_following", "alfworld", "webshop", "searchqa")
TEACHER_FOLDERS = ("math", "code", "instruction_following", "ALFWorld", "WebShop", "SearchQA")
COMPONENTS = ("teacher_switch", "rollout", "student_scoring", "teacher_scoring",
              "reference_scoring", "routing", "update", "teacher_in_update")
SUMMARY_FIELDS = ("method", "status", "exit_code", "completed_steps", "wall_seconds",
                  "train_step_seconds", "mean_step_seconds", "calibration_seconds",
                  "other_wall_seconds", "results_dir", "console_log")
STEP_FIELDS = ("method", "step", "domain", "step_seconds", "valid_tokens", "loss",
               *(f"{key}_seconds" for key in COMPONENTS))


def now():
    return datetime.now(ZoneInfo("Asia/Shanghai"))


def positive(value):
    number = int(value)
    if number < 1:
        raise argparse.ArgumentTypeError("must be positive")
    return number


def parser():
    result = argparse.ArgumentParser(description=__doc__)
    result.add_argument("--devices", default="0,1", help="physical GPU indices; default: 0,1 (overrides inherited GPU variables)")
    result.add_argument("--methods", default="all", help="all (default), or a comma-separated subset of: " + ",".join(METHODS))
    result.add_argument("--steps", type=positive, default=7)
    result.add_argument("--batch-size", type=positive, default=32)
    result.add_argument("--suite-name", help="unique directory name; default includes Shanghai time and PID")
    result.add_argument("--search-url", default="http://127.0.0.1:18081/retrieve")
    result.add_argument("--stop-on-error", action="store_true", help="stop after a failed method; default: test the remaining methods")
    result.add_argument("--dry-run", action="store_true", help="print commands/paths without training or creating reports")
    return result


def build_plan(args, root=PROJECT_ROOT, code=CODE_ROOT):
    root = Path(root).resolve()
    methods = list(METHODS) if args.methods == "all" else [value.strip() for value in args.methods.split(",")]
    if not methods or len(set(methods)) != len(methods) or any(m not in METHODS for m in methods):
        raise ValueError(f"--methods must be a unique subset of {','.join(METHODS)}")
    devices = [value.strip() for value in args.devices.split(",")]
    if any(not value.isdecimal() for value in devices) or len(set(map(int, devices))) != len(devices):
        raise ValueError("--devices must list unique GPU indices, e.g. 0,1")
    args.devices = ",".join(str(int(value)) for value in devices)
    name = args.suite_name or f"mopd_methods_{args.steps}steps_{now():%Y%m%d_%H%M%S}_{os.getpid()}"
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*", name):
        raise ValueError("--suite-name must use letters, digits, '_', '-' or '.' and start with a letter/digit")
    student = root / "models/pretrained_models/Qwen3.5-2B"
    teachers = [root / f"models/teacher_models/Qwen3.5-2B-GRPO-{folder}" for folder in TEACHER_FOLDERS]
    runs = []
    for method in methods:
        run_name = f"{name}/{method}"
        command = ["bash", str(Path(code) / "scripts/mopd.sh"), "train", "--project-root", str(root),
                   "--student", str(student), "--domains", ",".join(DOMAINS)]
        for domain, teacher in zip(DOMAINS, teachers):
            command += ["--teacher", f"{domain}={teacher}"]
        command += ["--method", method, "--steps", str(args.steps), "--batch-size", str(args.batch_size),
                    "--gpus", str(len(devices)), "--top-k", "32", "--seed", "0", "--no-save",
                    "--search-url", args.search_url, "--run-name", run_name]
        if method in REFERENCE_METHODS:
            command += ["--reference", str(student)]
        runs.append({"method": method, "run_name": run_name, "command": command, "status": "pending",
                     "results_dir": str(root / "train_details" / run_name),
                     "console_log": str(root / "logs/train" / run_name / "console.log")})
    return {"suite_name": name, "project_root": str(root), "devices": args.devices,
            "steps": args.steps, "batch_size": args.batch_size, "top_k": 32,
            "domains": list(DOMAINS), "validation": False, "save_checkpoints": False,
            "report_dir": str(root / "logs/train" / name),
            "model_paths": [str(path) for path in (student, *teachers)], "runs": runs}


def inspect_run(run, expected_steps):
    """Require the actual completed steps, not merely a zero shell exit status."""
    directory = Path(run["results_dir"])
    issues, records = [], []
    try:
        status = json.loads((directory / "status.json").read_text())
        if not isinstance(status, dict):
            raise ValueError("training status must be an object")
    except (OSError, ValueError):
        status = {}
        issues.append("Missing or unreadable training status.json")
    metrics = directory / "metrics.jsonl"
    if metrics.is_file():
        for number, line in enumerate(metrics.read_text().splitlines(), 1):
            try:
                record = json.loads(line)
                if not isinstance(record, dict):
                    raise ValueError("metric row must be an object")
            except ValueError:
                issues.append(f"Malformed metrics line {number}")
                continue
            if record.get("phase") == "train":
                records.append(record)
    if status.get("status") != "completed" or status.get("step") != expected_steps:
        issues.append(f"Training did not complete {expected_steps} steps: {status.get('error') or status.get('status')}")
    if [row.get("step") for row in records] != list(range(1, expected_steps + 1)):
        issues.append("Recorded steps are not the complete requested sequence")
    steps = []
    for row in records:
        item = {"method": run["method"], "step": row.get("step"), "domain": row.get("domain")}
        fields = {"step_seconds": "time/step", "valid_tokens": "valid_tokens", "loss": "loss",
                  **{f"{key}_seconds": f"time/{key}" for key in COMPONENTS}}
        for target, source in fields.items():
            value = row.get(source, 0 if source.startswith("time/") and source != "time/step" else None)
            if not isinstance(value, (float, int)) or not math.isfinite(value):
                issues.append(f"Step {row.get('step')}: missing/nonfinite {source}")
                value = None
            item[target] = value
        if row.get("optimizer_updates") != 1 or (item["valid_tokens"] or 0) <= 0:
            issues.append(f"Step {row.get('step')}: no valid optimizer update")
        steps.append(item)
    calibration = None
    calibration_file = directory / "calibration.json"
    if calibration_file.is_file():
        try:
            calibration = float(json.loads(calibration_file.read_text())["seconds"])
            if not math.isfinite(calibration) or calibration < 0:
                raise ValueError("invalid calibration time")
        except (ValueError, KeyError, TypeError):
            calibration = None
            issues.append("Invalid calibration.json timing")
    if run["method"] == "trust_mopd" and calibration is None:
        issues.append("TrustMOPD calibration did not finish or its report is missing")
    total = sum(item["step_seconds"] or 0 for item in steps)
    by_domain = {}
    for domain in DOMAINS:
        rows = [item for item in steps if item["domain"] == domain]
        if rows:
            by_domain[domain] = {"steps": len(rows), **{
                f"mean_{key}": sum(row[key] or 0 for row in rows) / len(rows)
                for key in ("step_seconds", *(f"{name}_seconds" for name in COMPONENTS))}}
    run.update(completed_steps=len(records), train_step_seconds=total,
               mean_step_seconds=total / len(steps) if steps else None, calibration_seconds=calibration,
               other_wall_seconds=run["wall_seconds"] - total - (calibration or 0),
               by_domain=by_domain, step_timings=steps, errors=issues, training_status=status)
    return not issues


def write_reports(plan):
    directory = Path(plan["report_dir"])
    path = directory / "summary.json"
    temporary = path.with_suffix(".json.tmp")
    temporary.write_text(json.dumps(plan, ensure_ascii=False, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)
    for filename, fields, rows in (
        ("summary.csv", SUMMARY_FIELDS, plan["runs"]),
        ("steps.csv", STEP_FIELDS, [row for run in plan["runs"] for row in run.get("step_timings", [])]),
    ):
        temporary = directory / f"{filename}.tmp"
        with temporary.open("w", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=fields, extrasaction="ignore")
            writer.writeheader()
            writer.writerows(rows)
        temporary.replace(directory / filename)


def execute(plan, *, stop_on_error=False):
    root = Path(plan["project_root"])
    for base in ("logs/train", "train_details", "checkpoints"):
        path = root / base / plan["suite_name"]
        if path.exists() or path.is_symlink():
            raise FileExistsError(f"Refusing to reuse existing suite directory: {path}")
    for model in plan["model_paths"]:
        if not (Path(model) / "config.json").is_file():
            raise FileNotFoundError(f"Missing model config.json: {model}")
    directory = Path(plan["report_dir"])
    directory.mkdir(parents=True)
    environment = dict(os.environ, CUDA_VISIBLE_DEVICES=plan["devices"], GPU_ID=plan["devices"])
    active, interrupted, interrupt_time = None, None, None

    def on_signal(signum, frame):
        nonlocal interrupted, interrupt_time
        if interrupted is None:
            interrupted, interrupt_time = signum, time.monotonic()
            if active is not None and active.poll() is None:
                # SIGINT lets the Python driver run its Ray/retriever cleanup.
                try:
                    os.killpg(active.pid, signal.SIGINT)
                except ProcessLookupError:
                    pass

    handlers = {s: signal.signal(s, on_signal) for s in (signal.SIGINT, signal.SIGTERM, signal.SIGHUP)}
    begin = time.monotonic()
    plan.update(status="running", started_at=now().isoformat(), pid=os.getpid())

    def log(message):
        line = f"[{now().isoformat(timespec='seconds')}] {message}"
        print(line, flush=True)
        with (directory / "suite.log").open("a") as stream:
            stream.write(line + "\n")

    try:
        write_reports(plan)
        log(f"GPUs={plan['devices']}; methods={len(plan['runs'])}; steps/method={plan['steps']}; batch={plan['batch_size']}")
        log(f"Reports: {directory}; validation/checkpoints disabled; Trust calibration is additional work")
        for run in plan["runs"]:
            if interrupted:
                break
            run.update(status="running", started_at=now().isoformat())
            write_reports(plan)
            log(f"START {run['method']}: {shlex.join(run['command'])}")
            started = time.monotonic()
            try:
                active = subprocess.Popen(run["command"], env=environment, start_new_session=True)
                if interrupted and active.poll() is None:
                    try:
                        os.killpg(active.pid, signal.SIGINT)
                    except ProcessLookupError:
                        pass
                while active.poll() is None:
                    try:
                        active.wait(timeout=1)
                    except subprocess.TimeoutExpired:
                        if interrupted and time.monotonic() - interrupt_time > 60:
                            try:
                                os.killpg(active.pid, signal.SIGKILL)
                            except ProcessLookupError:
                                pass
                run["exit_code"] = active.returncode
            except OSError as error:
                run.update(exit_code=127, launch_error=str(error))
            finally:
                active = None
                run.update(wall_seconds=time.monotonic() - started, ended_at=now().isoformat())
            valid = inspect_run(run, plan["steps"])
            run["status"] = "interrupted" if interrupted else "completed" if run["exit_code"] == 0 and valid else "failed"
            write_reports(plan)
            log(f"END {run['method']}: {run['status']}; steps={run['completed_steps']}/{plan['steps']}; wall={run['wall_seconds']:.1f}s; exit={run['exit_code']}")
            if run["errors"]:
                log("; ".join(run["errors"]))
            if interrupted or stop_on_error and run["status"] != "completed":
                break
        for run in plan["runs"]:
            if run["status"] == "pending":
                run["status"] = "not_run"
        succeeded = all(run["status"] == "completed" for run in plan["runs"])
        plan.update(status="interrupted" if interrupted else "completed" if succeeded else "failed",
                    ended_at=now().isoformat(), wall_seconds=time.monotonic() - begin)
        write_reports(plan)
        log(f"Suite {plan['status']}; elapsed={plan['wall_seconds']:.1f}s; summary={directory / 'summary.csv'}")
        return 128 + interrupted if interrupted else 0 if succeeded else 1
    finally:
        for signum, handler in handlers.items():
            signal.signal(signum, handler)


def main():
    arguments = parser()
    args = arguments.parse_args()
    try:
        plan = build_plan(args)
        if args.dry_run:
            print(json.dumps(plan, indent=2, ensure_ascii=False))
            return 0
        return execute(plan, stop_on_error=args.stop_on_error)
    except (ValueError, OSError) as error:
        arguments.error(str(error))


if __name__ == "__main__":
    raise SystemExit(main())
