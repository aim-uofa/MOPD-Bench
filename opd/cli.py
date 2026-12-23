"""Unified experiment entry point; methods and benchmarks are orthogonal axes."""

import argparse
from contextlib import ExitStack
import csv
import itertools
import json
import os
from pathlib import Path
import subprocess
import sys
import time

from opd.runtime import PROJECT_ROOT, configure_paths
from opd.method_names import DEFAULT_METHOD, canonical_method_name


DEFAULT_METHODS = (
    f"{DEFAULT_METHOD},exopd,eopd,vopd,aopd,"
    "vanilla_opd_teacher_topk,vanilla_opd_student_topk"
)


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("command", choices=["list", "prepare", "doctor", "train", "eval", "smoke", "matrix", "summarize"])
    p.add_argument("--project-root", default=str(PROJECT_ROOT))
    p.add_argument("--method", type=canonical_method_name, default=DEFAULT_METHOD)
    p.add_argument("--benchmark", default="alfworld")
    p.add_argument("--student", help="absolute student checkpoint path; required for train/eval/smoke")
    p.add_argument("--teacher", help="absolute frozen teacher checkpoint path; required for train/eval/smoke/matrix")
    p.add_argument("--reference", help="absolute reference checkpoint path; defaults to the initial student path")
    p.add_argument("--profile", choices=["smoke", "standard"], default="standard")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--gpus", type=int, default=1)
    p.add_argument("--gpu-memory-utilization", type=float, default=0.2)
    p.add_argument("--rollout-backend", choices=["vllm", "hf"], default="vllm")
    p.add_argument("--steps", type=int)
    p.add_argument("--lr", type=float, default=1e-6)
    p.add_argument("--top-k", type=int, default=32,
                   help="distillation candidate count (default: 32); does not change the method's objective or rollout sampling")
    p.add_argument("--response-length", type=int)
    p.add_argument("--max-env-steps", type=int)
    p.add_argument("--eval-size", type=int)
    p.add_argument("--run-name")
    p.add_argument("--resume", help="global_step_N directory with actor/ and runner.json")
    p.add_argument("--no-eval", action="store_true")
    p.add_argument("--no-save", action="store_true")
    p.add_argument("--dry-run", action="store_true", help="resolve configuration only; does not claim execution")
    p.add_argument("--method-option", action="append", default=[], help="method-local key=value; repeatable")
    p.add_argument("--plugin", action="append", default=[], help="Python module registering additional methods")
    p.add_argument("--set", action="append", default=[], help="shared OmegaConf key=value override; repeatable")
    p.add_argument("--methods", default=DEFAULT_METHODS)
    p.add_argument("--benchmarks", default="alfworld,webshop,searchqa")
    p.add_argument("--students", help="comma-separated absolute student paths; required for matrix")
    p.add_argument("--seeds", default="42")
    p.add_argument("--continue-on-error", action="store_true")
    return p


def matrix(args):
    from opd.config import build_config

    def axis(value, label):
        if value is None:
            raise ValueError(f"Matrix requires explicit --{label}")
        values = [item.strip() for item in value.split(",")]
        if label == "methods":
            values = [canonical_method_name(item) for item in values]
        if not all(values):
            raise ValueError(f"Matrix {label} contains an empty entry")
        if len(values) != len(set(values)):
            raise ValueError(f"Matrix {label} contains duplicate entries")
        return values

    if args.resume:
        raise ValueError("Matrix runs need separate checkpoints; use train --resume for an individual run")
    if args.teacher is None:
        raise ValueError("Matrix requires an explicit --teacher checkpoint path")
    entries = itertools.product(axis(args.methods, "methods"), axis(args.benchmarks, "benchmarks"),
                                axis(args.students, "students"), axis(args.seeds, "seeds"))
    stamp = time.strftime("%Y%m%d_%H%M%S")
    commands = []
    errors = []
    for method, benchmark, student, seed in entries:
        student_label = Path(student).name
        name = f"{args.run_name or 'matrix_' + stamp}_{method}_{benchmark}_{student_label}_{seed}"
        command = [sys.executable, "-m", "opd.cli", "train", "--project-root", args.project_root,
                   "--method", method, "--benchmark", benchmark, "--student", student,
                   "--teacher", args.teacher, "--profile", args.profile, "--seed", seed,
                   "--gpus", str(args.gpus), "--gpu-memory-utilization", str(args.gpu_memory_utilization),
                   "--rollout-backend", args.rollout_backend, "--top-k", str(args.top_k), "--lr", str(args.lr), "--run-name", name]
        for flag, value in [("--steps", args.steps), ("--response-length", args.response_length),
                            ("--max-env-steps", args.max_env_steps), ("--eval-size", args.eval_size), ("--reference", args.reference)]:
            if value is not None:
                command += [flag, str(value)]
        for flag, values in [("--method-option", args.method_option), ("--set", args.set), ("--plugin", args.plugin)]:
            for value in values:
                command += [flag, value]
        if args.no_eval:
            command.append("--no-eval")
        if args.no_save:
            command.append("--no-save")
        # Parse exactly the command that will run, including method-local and
        # shared overrides. Validate every combination before any execution.
        try:
            config = build_config(parser().parse_args(command[3:]))
        except (Exception, SystemExit) as error:
            errors.append({"name": name, "error": f"{type(error).__name__}: {error}"})
            continue
        commands.append({"name": name, "command": command, "config_validated": True,
                         "resolved": {"method": config.actor_rollout_ref.opd.method,
                                      "method_label": config.actor_rollout_ref.opd.method_label,
                                      "benchmark": config.opd_run.benchmark,
                                      "student": config.actor_rollout_ref.model.path,
                                      "teacher": config.actor_rollout_ref.opd.teacher_path,
                                      "top_k": config.actor_rollout_ref.opd.top_k,
                                      "root": config.opd_run.root,
                                      "search_url": config.env.search.search_url}})
    if errors:
        print(json.dumps({"status": "configuration_failed", "combinations": len(commands) + len(errors),
                          "validated": len(commands), "errors": errors}, indent=2), file=sys.stderr)
        return 1
    if args.dry_run:
        print(json.dumps({"status": "planned_only", "config_validated": True,
                          "combinations": len(commands), "runs": commands}, indent=2))
        return 0
    log_dir = Path(args.project_root) / "logs" / f"matrix_{stamp}"
    log_dir.mkdir(parents=True, exist_ok=False)
    records = []
    with ExitStack() as services:
        retrievers = set()
        for entry in commands:
            resolved = entry["resolved"]
            if resolved["benchmark"] == "searchqa" and resolved["search_url"] not in retrievers:
                from opd.training.services import RetrieverService
                services.enter_context(RetrieverService(resolved["root"], resolved["search_url"]))
                retrievers.add(resolved["search_url"])
            print(f"Running {entry['name']}", flush=True)
            begin = time.perf_counter()
            with (log_dir / f"{entry['name']}.log").open("w") as stream:
                completed = subprocess.run(entry["command"], stdout=stream, stderr=subprocess.STDOUT, check=False)
            records.append({**entry, "returncode": completed.returncode, "seconds": time.perf_counter() - begin})
            (log_dir / "matrix.json").write_text(json.dumps(records, indent=2) + "\n")
            if completed.returncode and not args.continue_on_error:
                return completed.returncode
    return int(any(record["returncode"] for record in records))


def _flatten_scalars(values, prefix):
    result = {}
    for key, value in values.items():
        name = f"{prefix}.{key}"
        if isinstance(value, dict):
            result.update(_flatten_scalars(value, name))
        elif isinstance(value, (str, int, float, bool)) or value is None:
            result[name] = value
    return result


def summarize(root):
    from omegaconf import OmegaConf
    rows = []
    for status_file in sorted((Path(root) / "results").glob("*/status.json")):
        folder = status_file.parent
        if not (folder / "config.yaml").exists():
            continue
        status = json.loads(status_file.read_text())
        cfg = OmegaConf.load(folder / "config.yaml")
        row = {"run": folder.name, "status": status["status"], "method": cfg.actor_rollout_ref.opd.method,
               "method_label": cfg.actor_rollout_ref.opd.get("method_label", cfg.actor_rollout_ref.opd.method),
               "benchmark": cfg.opd_run.benchmark, "student": cfg.actor_rollout_ref.model.path,
               "teacher": cfg.actor_rollout_ref.opd.teacher_path, "top_k": cfg.actor_rollout_ref.opd.get("top_k"),
               "self_teacher": cfg.actor_rollout_ref.opd.teacher_path == cfg.actor_rollout_ref.model.path,
               "teacher_mode": "frozen_initial_student" if cfg.actor_rollout_ref.opd.teacher_path == cfg.actor_rollout_ref.model.path else "frozen_external",
               "reference": cfg.actor_rollout_ref.opd.get("reference_path"), "profile": cfg.opd_run.profile,
               "seed": cfg.opd_run.seed, "seconds": status.get("seconds"), "error": status.get("error", "")}
        initialization = folder / "initialization.json"
        if initialization.exists():
            row.update(_flatten_scalars(json.loads(initialization.read_text()), "initialization"))
        metric_file = folder / "metrics.jsonl"
        if metric_file.exists():
            metrics = [json.loads(line) for line in metric_file.read_text().splitlines() if line]
            if metrics:
                row.update({key: metrics[-1].get(key) for key in ("step", "loss", "grad_norm")})
                row.update(_flatten_scalars(metrics[-1], "train"))
                row["training_steps_logged"] = len(metrics)
                time_keys = {key for metric in metrics for key, value in metric.items()
                             if key.startswith("time/") and isinstance(value, (int, float))}
                for key in sorted(time_keys):
                    values = [metric[key] for metric in metrics if isinstance(metric.get(key), (int, float))]
                    row[f"train.{key}_mean"] = sum(values) / len(values)
                memory = [metric["peak_gpu_memory_gb"] for metric in metrics
                          if isinstance(metric.get("peak_gpu_memory_gb"), (int, float))]
                if memory:
                    row["train.peak_gpu_memory_gb_max"] = max(memory)
        evals = sorted(folder.glob("eval_step_*.json"), key=lambda path: int(path.stem.rsplit("_", 1)[1]))
        if evals:
            row.update(_flatten_scalars(json.loads(evals[-1].read_text()), "eval"))
            row["eval.file"] = str(evals[-1])
        rows.append(row)
    destination = Path(root) / "results/summary.json"
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(json.dumps(rows, ensure_ascii=False, indent=2, allow_nan=False) + "\n")
    keys = sorted(set().union(*(row.keys() for row in rows))) if rows else ["run", "status", "method", "method_label"]
    with destination.with_suffix(".csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=keys)
        writer.writeheader()
        writer.writerows(rows)
    print(destination)


def main():
    argument_parser = parser()
    args = argument_parser.parse_args()
    if args.command in {"train", "eval", "smoke", "matrix"}:
        required = ("students", "teacher") if args.command == "matrix" else ("student", "teacher")
        missing = [f"--{name}" for name in required if getattr(args, name) is None]
        if missing:
            argument_parser.error("explicit model paths required: " + ", ".join(missing))
    configure_paths(args.project_root)
    os.environ.setdefault("CUDA_VISIBLE_DEVICES", "0")
    from opd.methods import get_method, list_methods, load_method_plugin
    for plugin in args.plugin:
        load_method_plugin(plugin)
    if args.command == "list":
        print(json.dumps({name: {"label": get_method(name).label, "defaults": get_method(name).config.as_dict(), "requirements": sorted(get_method(name).requirements)} for name in list_methods()}, indent=2))
        return 0
    if args.command == "summarize":
        summarize(args.project_root)
        return 0
    if args.command == "matrix":
        return matrix(args)
    if args.command in {"prepare", "doctor"}:
        # Asset preparation/inspection does not load or select any model.
        from opd.benchmarks import build_benchmark_config, prepare_benchmark_data, validate_benchmark_assets
        from omegaconf import OmegaConf
        config = OmegaConf.merge(build_benchmark_config(args.benchmark, args.project_root, args.profile,
                                 seed=args.seed, val_batch_size=args.eval_size), OmegaConf.from_dotlist(args.set))
        if args.dry_run:
            print(OmegaConf.to_yaml(config))
            return 0
        report = validate_benchmark_assets(args.benchmark, args.project_root, check_retriever=False)
        if args.command == "prepare":
            report["prepared"] = prepare_benchmark_data(args.benchmark, args.project_root, args.profile,
                seed=args.seed, train_batch_size=config.data.train_batch_size,
                val_batch_size=config.data.val_batch_size, rollout_n=config.env.rollout.n)
        print(json.dumps(report, indent=2))
        return 0
    if args.command == "smoke":
        args.profile = "smoke"
        if args.max_env_steps is None:
            args.max_env_steps = 2
    from opd.config import build_config
    from omegaconf import OmegaConf
    config = build_config(args)
    if args.dry_run:
        print(OmegaConf.to_yaml(config))
        return 0
    from opd.training.runner import run
    print(run(config))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
