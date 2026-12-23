"""Assemble independently generated evaluation shards using the original graders."""

from collections import Counter
from contextlib import ExitStack
import json
import os
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory
import time
from types import SimpleNamespace

from opd.benchmarks.agentrl_protocol import SEARCH_EVAL_COUNTS
from opd.benchmarks.datasets import iter_records, prepare_dataset
from opd.benchmarks.env_cache import FULL_SIZES
from opd.benchmarks.eval_runner import (AGENT_DOMAINS, agent_shard, grade_single, paper_columns,
    report_entry, save_report, truncation_metrics, write_json)
from opd.benchmarks.evaluation import aggregate_summaries
from opd.runtime import run_output_directory


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def wait_shard_completed(path, timeout=65.0):
    if os.environ.get("OPD_REQUIRE_TPU") != "1":
        if read_json(path / "status.json")["status"] != "completed":
            raise ValueError(f"Evaluation did not complete: {path}")
        return
    deadline = time.monotonic() + timeout
    while True:
        try:
            os.listdir(path)
        except OSError:
            pass
        try:
            data = read_json(path / "status.json")
            status = data.get("status") if isinstance(data, dict) else None
        except (OSError, ValueError):
            status = None
        if status == "completed":
            return
        if (status is not None and status != "running") or time.monotonic() >= deadline:
            raise ValueError(f"Evaluation did not complete: {path}")
        time.sleep(2.0)


def ordered_shards(paths):
    ranked = {}
    first = None
    for path in paths:
        wait_shard_completed(path)
        config = read_json(path / "config.json")
        world, rank = config.get("shard_world", 1), config.get("shard_index", 0)
        if world != len(paths) or rank not in range(world) or rank in ranked:
            raise ValueError(f"Missing or duplicate shard: rank={rank}, world={world}, inputs={len(paths)}")
        if first is None:
            first = config
        for key in ("model", "benchmarks", "seeds", "temperature", "limit", "benchmark_decoding",
                    "max_env_steps", "agent_response_length", "agentrl_commit"):
            if config[key] != first[key]:
                raise ValueError(f"Incompatible shard {key}: {path}")
        if config.get("benchmark_seeds") != first.get("benchmark_seeds"):
            raise ValueError(f"Incompatible shard benchmark_seeds: {path}")
        ranked[rank] = (path, config)
    return [ranked[i] for i in range(len(paths))]


def merge_single(benchmark, seed, configs, destination, root, dataset, task_ids, full, reuse):
    settings = configs[0][1]["benchmark_decoding"][benchmark]
    positions = {}
    contributors = []
    reasons = []
    filename = f"seed_{seed}.jsonl"
    with ExitStack() as stack:
        for rank, (source, _) in enumerate(configs):
            assigned = set(task_ids[rank::len(configs)])
            path = source / benchmark / filename
            if not assigned and not path.exists():
                continue
            if assigned:
                contributors.append(path.parent)
            stream = stack.enter_context(path.open("rb"))
            while True:
                offset = stream.tell()
                line = stream.readline()
                if not line:
                    break
                record = json.loads(line)
                key = record["task_id"]
                if record["seed"] != seed or key not in assigned:
                    raise ValueError(f"Duplicate, unexpected or wrong-seed record {key} in {path}")
                assigned.remove(key)
                positions[key] = (stream, offset, record["finish_reason"])
            if assigned:
                raise ValueError(f"Missing {len(assigned)} task(s) in {path}")
        with (destination / filename).open("wb") as merged:
            for task_id in task_ids:
                stream, offset, reason = positions[task_id]
                stream.seek(offset)
                merged.write(stream.readline().rstrip(b"\r\n") + b"\n")
                reasons.append(reason)

    if reuse and len(contributors) == 1:
        source = contributors[0]
        metrics = read_json(source / f"seed_{seed}.json")
        if ("columns" in metrics and metrics["seed"] == seed and metrics["episodes"] == len(task_ids)
                and metrics["decoding"] == settings
                and metrics["dataset_manifest"] == read_json(dataset.with_suffix(".manifest.json"))):
            metrics.update(full_coverage=full, **truncation_metrics(reasons))
            write_json(destination / f"seed_{seed}.json", metrics)
            shutil.copyfile(source / f"seed_{seed}.graded.json", destination / f"seed_{seed}.graded.json")
            return metrics
    return grade_single(benchmark, destination, seed, root, settings, dataset, reasons, full)


def merge_agent(benchmark, seed, configs, destination):
    config = configs[0][1]
    limit = min(config["limit"] or FULL_SIZES[benchmark], FULL_SIZES[benchmark])
    full = limit == FULL_SIZES[benchmark]
    summaries, reasons, source_counts = [], [], Counter()
    filename = f"seed_{seed}.jsonl"
    metrics = None
    with (destination / filename).open("wb") as merged:
        for path, shard_config in configs:
            b_seeds = (config.get("benchmark_seeds") or {}).get(benchmark, config["seeds"])
            seeds, indices, split_questions = agent_shard(benchmark, b_seeds, SimpleNamespace(**shard_config))
            source = path / benchmark
            if seed not in seeds or not indices:
                if (source / filename).exists():
                    raise ValueError(f"Unexpected trajectories in {source / filename}")
                continue
            local = read_json(source / f"seed_{seed}.json")
            if local["seed"] != seed or local["episodes"] != len(indices):
                raise ValueError(f"Incorrect episode count or seed in {source} for seed {seed}")
            seen = {}
            with (source / filename).open("rb") as stream:
                for line in stream:
                    record = json.loads(line)
                    index = record["dataset_index"]
                    if index not in indices:
                        raise ValueError(f"Unassigned trajectory index {index} in {source}")
                    seen[index] = record["data_source"]
                    reasons.append(record["finish_reason"])
                    merged.write(line.rstrip(b"\r\n") + b"\n")
            if len(seen) != len(indices):
                raise ValueError(f"Missing trajectories in {source}")
            source_counts.update(seen.values())
            if split_questions:
                summaries.extend(read_json(source / f"seed_{seed}.summaries.json"))
            else:
                metrics = local
    if metrics is None:
        metrics = aggregate_summaries(summaries, expected_episodes=limit,
            expected_source_counts=SEARCH_EVAL_COUNTS if full else None)
    if benchmark == "searchqa" and full and source_counts != SEARCH_EVAL_COUNTS:
        raise ValueError(f"SearchQA trajectory source coverage mismatch: {source_counts}")
    settings = config["benchmark_decoding"][benchmark]
    metrics.update(seed=seed, temperature=settings["temperature"], full_coverage=full, decoding=settings,
                   response_length=settings["response_length"], **truncation_metrics(reasons),
                   columns=paper_columns(benchmark, metrics, full=full))
    write_json(destination / f"seed_{seed}.json", metrics)
    return metrics


def merge_eval(args):
    configs = ordered_shards([Path(path).resolve() for path in args.shards])
    config = configs[0][1]
    root = Path(args.project_root)
    output = run_output_directory(args.output_dir, None, root)
    if output.exists() or any(output.is_relative_to(path) for path, _ in configs):
        raise ValueError(f"Merge requires a new output directory outside the input shards: {output}")
    output.parent.mkdir(parents=True, exist_ok=True)
    started = time.perf_counter()
    # Publish the complete run together. A failed or interrupted grader can be retried.
    temp_parent = None if os.environ.get("OPD_REQUIRE_TPU") == "1" else output.parent
    with TemporaryDirectory(dir=temp_parent, prefix="mopd-merge-") as temporary:
        staging = Path(temporary) / "result"
        staging.mkdir()
        report = {}
        for benchmark in config["benchmarks"]:
            begin = time.perf_counter()
            destination = staging / benchmark
            destination.mkdir()
            if benchmark not in AGENT_DOMAINS:
                dataset = prepare_dataset(root, benchmark)
                task_ids = [row["task_id"] for row in iter_records(dataset)]
                selected = task_ids[:config["limit"]]
            runs = []
            b_seeds = (config.get("benchmark_seeds") or {}).get(benchmark, config["seeds"])
            for seed in b_seeds:
                if benchmark in AGENT_DOMAINS:
                    metrics = merge_agent(benchmark, seed, configs, destination)
                else:
                    metrics = merge_single(benchmark, seed, configs, destination, root, dataset, selected,
                                           len(selected) == len(task_ids), args.skip_existing_grade)
                runs.append({key: value for key, value in metrics.items() if key != "details"})
            report[benchmark] = report_entry(benchmark, runs, SimpleNamespace(**config), time.perf_counter() - begin)
        save_report(staging, report)
        write_json(staging / "config.json", {**config, "command": "merge-eval", "output_dir": str(output),
                   "project_root": str(root), "run_name": output.name, "shard_index": 0, "shard_world": 1,
                   "skip_grading": False, "parallelism": {"type": "merged", "shards": [
                       {"path": str(path), "parallelism": item["parallelism"]} for path, item in configs]}})
        write_json(staging / "status.json", {"status": "completed", "error": None, "cleanup_errors": [],
                                            "seconds": time.perf_counter() - started})
        try:
            staging.rename(output)
        except OSError:
            try:
                shutil.copytree(staging, output)
            except BaseException:
                shutil.rmtree(output, ignore_errors=True)
                raise
    return output
