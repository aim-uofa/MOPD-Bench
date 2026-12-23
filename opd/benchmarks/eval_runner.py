"""Standalone HF-checkpoint evaluation across the fourteen requested benchmarks."""

import csv
from contextlib import contextmanager
import json
import os
from pathlib import Path
import subprocess
import sys
import time

import numpy as np
from tqdm import tqdm

from opd.benchmarks.catalog import AGENTRL_COMMIT, expand_benchmarks
from opd.benchmarks.devices import is_tpu, tpu_layout
from opd.benchmarks.config import build_benchmark_config
from opd.benchmarks.agentrl_protocol import ALFWORLD_TASKS, SEARCH_SOURCES, SEARCH_EVAL_COUNTS
from opd.runtime import configure_paths, configure_mopd_outputs, ray_job_temp_dir
from opd.benchmarks.env_cache import CACHED_BENCHMARKS, FULL_SIZES, EvaluationEnvCache, evaluation_pool_cpus

AGENT_DOMAINS = {"alfworld", "webshop", "searchqa"}
# Shared by standalone evaluation and training validation for all single-turn benchmarks.
SINGLE_RESPONSE_LENGTH = 16384
POOLED_SEED_BENCHMARKS = frozenset({"aime24", "aime25", "hmmt25"})


def resolve_eval_seed_schedule(args, benchmarks):
    """Resolve base seed list and per-benchmark seed map (supporting --comp-math-seeds for competition math)."""
    explicit_seeds = getattr(args, "seeds", None)
    num_seeds = getattr(args, "num_seeds", None)
    comp_math_seeds = getattr(args, "comp_math_seeds", None)

    if explicit_seeds is not None:
        base_seeds = list(explicit_seeds)
        comp_seeds = list(explicit_seeds)
    else:
        if num_seeds is None:
            num_seeds = 1
        base_seeds = list(range(num_seeds))
        comp_seeds = list(range(comp_math_seeds)) if comp_math_seeds is not None else list(base_seeds)

    args.seeds = base_seeds
    args.num_seeds = len(base_seeds)
    if comp_math_seeds is not None:
        args.comp_math_seeds = len(comp_seeds)
    return base_seeds, {
        b: (list(comp_seeds) if b in POOLED_SEED_BENCHMARKS else list(base_seeds))
        for b in benchmarks
    }


def search_batch_size(args):
    replicas = getattr(args, "data_parallel_size", None) or args.gpus
    return args.batch_size if args.batch_size is not None else 32 * replicas


def seed_batching(benchmark, seeds):
    return "pooled" if benchmark in POOLED_SEED_BENCHMARKS and len(seeds) > 1 else "sequential"


def decoding_settings(benchmark, args):
    """Resolve actual limits, including agent prompt caps from the task protocol."""
    settings = {"temperature": args.temperature, "top_p": 1.0, "top_k": -1,
                "enable_thinking": False}
    if benchmark in AGENT_DOMAINS:
        fragment = build_benchmark_config(benchmark, args.project_root, "standard")
        settings.update(response_length=args.agent_response_length,
                        max_prompt_length=fragment["data"]["max_prompt_length"],
                        prompt_truncation=fragment["data"]["truncation"],
                        stop=list(fragment["env"]["rollout"]["stop"]),
                        include_stop_str_in_output=bool(fragment["env"]["rollout"]["stop"]),
                        max_env_steps=args.max_env_steps or fragment["env"]["max_steps"])
        if benchmark == "searchqa":
            settings["request_seed_policy"] = "eval_seed_plus_global_question_index_mod_2^32"
    else:
        settings.update(response_length=args.response_length if args.response_length is not None
                        else SINGLE_RESPONSE_LENGTH,
                        max_prompt_length=args.prompt_length, prompt_truncation="error", max_env_steps=1)
    if getattr(args, "data_parallel_size", None) is not None:
        settings["request_seed_policy"] = "engine_rng_no_per_request_seed"
    return settings


def truncation_metrics(finish_reasons):
    count = len(finish_reasons)
    truncated = sum(reason == "length" for reason in finish_reasons)
    return {"generated_responses": count, "truncated_responses": truncated,
            "truncation_rate": truncated / count if count else None}


def log_progress(message):
    # Plain, flushed lines remain readable in console.log / tail -f even when
    # tqdm uses carriage returns, and also mark time spent outside generation.
    print(f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] [eval] {message}", flush=True)


@contextmanager
def batch_progress(backend, benchmark, seed, offset, count, total, size):
    seed_label = f"seeds={','.join(map(str, seed))}" if isinstance(seed, (list, tuple)) else f"seed={seed}"
    label = f"{benchmark} {seed_label} batch={offset // size + 1}/{(total + size - 1) // size}"
    backend.progress_label, backend.generation_round = label, 0
    started = time.perf_counter()
    log_progress(f"{label}: starting questions {offset + 1}-{offset + count}; completed={offset}/{total}")
    try:
        yield
    except BaseException:
        log_progress(f"{label}: interrupted; completed={offset}/{total} (current batch incomplete)")
        raise
    else:
        log_progress(f"{label}: completed={offset + count}/{total}; batch_seconds={time.perf_counter() - started:.1f}")


class InferenceBackend:
    """vLLM inference only; also implements the agent collector's worker API."""

    world_size = 1
    is_tpu = False

    def __init__(self, model, args):
        settings = [decoding_settings(benchmark, args) for benchmark in expand_benchmarks(args.benchmarks)]
        self.response_length, self.temperature, self.seed = settings[0]["response_length"], args.temperature, 0
        self.progress_label, self.generation_round = "generation", 0
        self.is_tpu = is_tpu()
        if not self.is_tpu and (args.gpus > 1 or getattr(args, "force_ray_backend", False)):
            from verl.utils import hf_tokenizer
            from opd.benchmarks.inference_dp import QuestionParallelPool

            self.tokenizer = hf_tokenizer(str(model))
            self.pool = QuestionParallelPool(model, args)
            return

        from vllm import LLM

        max_model_len = max(item["max_prompt_length"] + item["response_length"] for item in settings)
        # Raising the output limit need not also enlarge the prefill token
        # budget. Keep its previous default ceiling; chunk longer prompts.
        if self.is_tpu:
            from opd.benchmarks.devices import patch_tpu_cleanup
            patch_tpu_cleanup()
            tp, dp, device_ids = tpu_layout(args)
            engine = dict(tensor_parallel_size=tp, data_parallel_size=dp, additional_config={
                "sharding": {"sharding_strategy": {"device_indexes": device_ids}}})
            log_progress(f"TPU engine: TP={tp}, DP={dp}, device_indexes={device_ids}")
        else:
            engine = dict(tensor_parallel_size=1, enforce_eager=True, gdn_prefill_backend="triton")
        engine_seed = (int(getattr(args, "shard_index", 0)) * 10007) if self.is_tpu else 0
        self.llm = LLM(model=str(model), dtype="bfloat16", **engine,
            max_model_len=max_model_len,
            gpu_memory_utilization=args.gpu_memory_utilization,
            max_num_seqs=getattr(args, "max_num_seqs", None) or (128 if self.is_tpu else 64), max_num_batched_tokens=min(max_model_len, 12288),
            enable_chunked_prefill=True, enable_prefix_caching=(not self.is_tpu or os.environ.get("OPD_DISABLE_PREFIX_CACHE", "1") != "1"),
            limit_mm_per_prompt={"image": 0, "video": 0}, seed=engine_seed)
        self.tokenizer = self.llm.get_tokenizer()

    def generate(self, prompt_ids, *, stop=None, request_seeds=None):
        if not len(prompt_ids):
            return []
        request_seeds = ([(self.seed + i) % (2**32) for i in range(len(prompt_ids))]
                         if request_seeds is None else request_seeds)
        if len(request_seeds) != len(prompt_ids):
            raise ValueError("Every evaluation prompt needs its own seed")
        if getattr(self, "pool", None) is not None:
            self.generation_round += 1
            label = f"{self.progress_label} round={self.generation_round}"
            return self.pool.generate(prompt_ids, request_seeds, self.response_length, self.temperature, stop, label)
        from vllm import SamplingParams

        # TPU uses the engine RNG; varying request seeds can trigger JAX recompilation.
        params = [SamplingParams(max_tokens=self.response_length, temperature=self.temperature,
                                 top_p=1.0, top_k=-1, n=1, seed=None if self.is_tpu else int(request_seeds[i]),
                                 stop=stop, include_stop_str_in_output=bool(stop))
                  for i in range(len(prompt_ids))]
        self.generation_round += 1
        label = f"{self.progress_label} round={self.generation_round}"
        log_progress(f"{label}: generating {len(prompt_ids)} prompts")

        def progress_bar(*args, **kwargs):
            # vLLM updates this when requests finish, including token throughput.
            # Keep it enabled through the launcher's tee pipe (not a TTY).
            # vLLM also reuses the factory for preprocessing; do not present
            # rendered prompts as completed generations.
            rendering = kwargs.get("desc", "").startswith("Rendering")
            kwargs.update(desc=label, unit="prompt", mininterval=1.0, disable=rendering)
            return tqdm(*args, **kwargs)

        outputs = self.llm.generate([{"prompt_token_ids": list(ids)} for ids in prompt_ids], params, use_tqdm=progress_bar)
        return [output.outputs[0] for output in outputs]

    def generate_sequences(self, prompts):
        import torch
        from verl import DataProto
        from verl.utils.model import compute_position_id_with_mask

        outputs = self.generate(prompts.non_tensor_batch["raw_prompt_ids"], stop=prompts.meta_info.get("stop"),
                                request_seeds=prompts.meta_info.get("evaluation_request_seeds"))
        response = torch.full((len(outputs), self.response_length), self.tokenizer.pad_token_id, dtype=torch.long)
        response_mask = torch.zeros_like(response)
        for i, output in enumerate(outputs):
            count = len(output.token_ids)
            response[i, :count] = torch.tensor(output.token_ids)
            response_mask[i, :count] = 1
        ids = prompts.batch["input_ids"].cpu()
        mask = torch.cat((prompts.batch["attention_mask"].cpu(), response_mask), dim=-1)
        return DataProto.from_dict(tensors={"prompts": ids, "responses": response,
            "input_ids": torch.cat((ids, response), dim=-1), "attention_mask": mask,
            "position_ids": compute_position_id_with_mask(mask)}, non_tensors={
                "finish_reason": np.array([output.finish_reason for output in outputs], dtype=object),
                "generated_tokens": np.array([len(output.token_ids) for output in outputs], dtype=object)})

    def close(self):
        if getattr(self, "pool", None) is not None:
            self.pool.close()
            return
        # vLLM V1 owns a separate EngineCore process. Relying on Python's
        # finalizer can deadlock with Ray/thread teardown after all scores exist.
        core = getattr(getattr(self.llm, "llm_engine", None), "engine_core", None)
        shutdown = getattr(core, "shutdown", None)
        if shutdown is not None:
            if self.is_tpu:
                shutdown()
            else:
                shutdown(timeout=10)


def paper_columns(benchmark, metrics, *, full):
    if benchmark == "alfworld":
        categories = metrics["categories"]
        if full and (set(categories) != set(ALFWORLD_TASKS.values()) or sum(x["episodes"] for x in categories.values()) != 140):
            raise ValueError("ALFWorld full evaluation must cover all six task categories and 140 games")
        return {**{name: 100 * categories[name]["success_rate"] for name in ALFWORLD_TASKS.values() if name in categories},
                "Overall": 100 * metrics["success_rate"]}
    if benchmark == "webshop":
        return {"Score": 100 * metrics["task_score"], "Acc.": 100 * metrics["success_rate"]}
    if benchmark == "searchqa":
        labels = ("NQ", "TriviaQA", "PopQA", "HotpotQA", "2Wiki", "MuSiQue", "Bamboogle")
        return {**{label: 100 * metrics["sources"][source]["em"] for source, label in zip(SEARCH_SOURCES, labels)
                   if source in metrics["sources"]}, "Overall": 100 * metrics["em_micro"]}
    fields = ("accuracy", "pass@1", "base_pass@1", "prompt_strict", "instruction_strict", "prompt_loose", "instruction_loose")
    return {key: 100 * metrics[key] for key in fields if key in metrics}


def agent_config(benchmark, args):
    from omegaconf import OmegaConf

    limit = FULL_SIZES[benchmark] if args.limit is None else min(args.limit, FULL_SIZES[benchmark])
    size = limit if benchmark in CACHED_BENCHMARKS else min(search_batch_size(args), limit)
    config = OmegaConf.create(build_benchmark_config(benchmark, args.project_root, "standard", seed=0,
        train_batch_size=1, val_batch_size=size, rollout_n=1, search_url=args.search_url))
    config.data.max_response_length = args.agent_response_length
    config.algorithm = {"filter_groups": {"enable": False}}
    if args.max_env_steps is not None:
        config.env.max_steps = args.max_env_steps
    return config


@contextmanager
def evaluation_environment(benchmark, config, args, env_cache):
    from agent_system.environments import make_envs, make_eval_env
    from opd.benchmarks import prepare_benchmark_data, validate_benchmark_assets

    def prepare():
        validate_benchmark_assets(benchmark, args.project_root, check_retriever=False, search_url=args.search_url)
        prepare_benchmark_data(benchmark, args.project_root, "standard", seed=0,
                              train_batch_size=1, val_batch_size=config.data.val_batch_size, rollout_n=1)

    if benchmark in CACHED_BENCHMARKS:
        if env_cache is None:
            with EvaluationEnvCache() as local_cache:
                with evaluation_environment(benchmark, config, args, local_cache) as env:
                    yield env
            return
        def create():
            prepare()
            from time import perf_counter
            started = perf_counter()
            env = make_eval_env(config)
            log_progress(f"{benchmark}: evaluation environment created in {perf_counter() - started:.1f}s")
            return env
        with env_cache.acquire(benchmark, config, create) as (env, hit):
            log_progress(f"{benchmark}: evaluation environment cache {'hit' if hit else 'miss'}")
            yield env
    else:
        prepare()
        train_env, env = make_envs(config)
        try:
            yield env
        finally:
            try:
                train_env.close()
            finally:
                env.close()


def agent_shard(benchmark, seeds, args):
    """Keep fixed environment pools whole; split SearchQA questions when seeds are scarce."""
    world, rank = getattr(args, "shard_world", 1), getattr(args, "shard_index", 0)
    limit = min(args.limit or FULL_SIZES[benchmark], FULL_SIZES[benchmark])
    if len(seeds) < world and benchmark == "searchqa":
        return seeds, range(rank, limit, world), True
    if len(seeds) < world:
        return seeds if rank == 0 else [], range(limit), False
    return seeds[rank::world], range(limit), False


def has_shard_work(benchmark, seeds, args):
    if benchmark not in AGENT_DOMAINS:
        return args.limit is None or getattr(args, "shard_index", 0) < args.limit
    assigned_seeds, indices, _ = agent_shard(benchmark, seeds, args)
    return bool(assigned_seeds and indices)


def evaluate_agent(benchmark, backend, args, directory, seeds, *, env_cache=None):
    seeds, assigned, partial = agent_shard(benchmark, seeds, args)
    if not seeds or not assigned:
        return []

    import pandas as pd
    from agent_system.multi_turn_rollout.rollout_loop import TrajectoryCollector
    from opd.benchmarks.evaluation import summarize_batch, aggregate_summaries
    from opd.training.runner import make_prompt_batch, dump_trajectories, write_json

    full_size = FULL_SIZES[benchmark]
    full = not partial and len(assigned) == full_size
    config = agent_config(benchmark, args)
    size = config.data.val_batch_size
    settings = decoding_settings(benchmark, args)
    collector = TrajectoryCollector(config, backend.tokenizer, processor=None)
    result = []
    with evaluation_environment(benchmark, config, args, env_cache) as env:
        frame = pd.read_parquet(config.data.val_files)
        for seed in seeds:
            backend.seed = seed
            backend.response_length = args.agent_response_length
            backend.temperature = settings["temperature"]
            summaries, finish_reasons = [], []
            for offset in range(0, len(assigned), size):
                indices = np.asarray(assigned[offset:offset + size])
                count = len(indices)
                with batch_progress(backend, benchmark, seed, offset, count, len(assigned), size):
                    if count < size:
                        indices = np.concatenate((indices, np.full(size - count, indices[-1])))
                    batch = make_prompt_batch(frame, indices, validate=True)
                    batch.non_tensor_batch["episode_valid"][count:] = False
                    batch.meta_info["do_sample"] = backend.temperature > 0
                    if benchmark == "searchqa":
                        # Both inference facades have world_size=1. The collector
                        # keeps this complete environment batch and its metadata
                        # across turns; only the backend shards requests onto GPUs.
                        batch.meta_info["evaluation_request_seeds"] = [(seed + int(i)) % 2**32 for i in indices]
                    rollout = collector.multi_turn_loop(batch, backend, env, is_train=False)
                    summaries.append(summarize_batch(rollout, benchmark))
                    valid = rollout.non_tensor_batch["episode_valid"].astype(bool)
                    finish_reasons.extend(rollout.non_tensor_batch["finish_reason"][valid].tolist())
                    dump_trajectories(directory / f"seed_{seed}.jsonl", rollout, backend.tokenizer, append=offset > 0)
            metrics = aggregate_summaries(summaries, expected_episodes=len(assigned),
                expected_source_counts=SEARCH_EVAL_COUNTS if benchmark == "searchqa" and full else None)
            if partial:
                write_json(directory / f"seed_{seed}.summaries.json", summaries)
                metrics["partial_shard"] = True
            metrics.update(seed=seed, temperature=backend.temperature, full_coverage=full,
                           response_length=backend.response_length, decoding=settings,
                           **truncation_metrics(finish_reasons),
                           columns=paper_columns(benchmark, metrics, full=full))
            write_json(directory / f"seed_{seed}.json", metrics)
            result.append(metrics)
            log_progress(f"{benchmark} seed={seed}: metrics saved; length-limited turns="
                         f"{metrics['truncated_responses']}/{metrics['generated_responses']}")
    return result


def evaluate_single(benchmark, backend, args, directory, seeds):
    from opd.benchmarks.datasets import prepare_dataset, read_records
    path = prepare_dataset(args.project_root, benchmark)
    rows = read_records(path)
    total = len(rows)
    if args.limit:
        rows = rows[:args.limit]
    if not rows:
        raise ValueError(f"{benchmark} evaluation dataset is empty")
    rank, world = getattr(args, "shard_index", 0), getattr(args, "shard_world", 1)
    indices = range(rank, len(rows), world)
    rows = rows[rank::world]
    if not rows:
        return []
    results = []
    settings = decoding_settings(benchmark, args)
    ids = [backend.tokenizer.encode(backend.tokenizer.apply_chat_template(json.loads(row["messages_json"]),
           tokenize=False, add_generation_prompt=True, enable_thinking=False), add_special_tokens=False) for row in rows]
    if any(len(prompt) > args.prompt_length for prompt in ids):
        raise ValueError(f"{benchmark} prompt exceeds --prompt-length; increase the limit to preserve the task")
    groups = [seeds] if seed_batching(benchmark, seeds) == "pooled" else [[seed] for seed in seeds]
    for group in groups:
        backend.seed, backend.response_length = group[0], settings["response_length"]
        backend.temperature = settings["temperature"]
        # Pool (question, seed) requests for the small repeated math sets.
        # Preserve seed + original question index, not the flattened row index.
        request_seeds = [(seed + i) % 2**32 for seed in group for i in indices]
        count = len(rows) * len(group)
        label = group if len(group) > 1 else group[0]
        with batch_progress(backend, benchmark, label, 0, count, count, count):
            outputs = backend.generate(ids * len(group), request_seeds=request_seeds)
            if len(outputs) != count:
                raise RuntimeError(f"{benchmark}: expected {count} responses, got {len(outputs)}")
        # Save every seed's samples before grading, so a grader failure cannot
        # discard already completed generations for the other pooled seeds.
        seed_records = {}
        for group_index, seed in enumerate(group):
            records = []
            start = group_index * len(rows)
            for i, (row, output) in enumerate(zip(rows, outputs[start:start + len(rows)])):
                records.append({"task_id": row["task_id"], "response": output.text,
                    "seed": seed, "sampling_seed": request_seeds[start + i],
                    "reference": json.loads(row["reference_json"]), "finish_reason": output.finish_reason,
                    "generated_tokens": len(output.token_ids)})
            seed_records[seed] = records
            with (directory / f"seed_{seed}.jsonl").open("w") as stream:
                for record in records:
                    stream.write(json.dumps(record, ensure_ascii=False) + "\n")
        for seed, records in seed_records.items():
            if getattr(args, "skip_grading", False):
                metrics = {"seed": seed, "episodes": len(records), "full_coverage": False,
                           "shard_index": rank, "shard_world": world, "status": "ungraded_shard"}
                write_json(directory / f"seed_{seed}.json", metrics)
            else:
                metrics = grade_single(benchmark, directory, seed, args.project_root, settings, path,
                                       [row["finish_reason"] for row in records], world == 1 and len(rows) == total)
            results.append({key: value for key, value in metrics.items() if key != "details"})
    return results


def write_json(path, value):
    target = Path(path)
    payload = json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
    if os.environ.get("OPD_REQUIRE_TPU") == "1":
        tmp = target.with_name(f".{target.name}.tmp.{os.getpid()}.{time.time_ns()}")
        tmp.write_text(payload, encoding="utf-8")
        os.replace(tmp, target)
        return
    target.write_text(payload, encoding="utf-8")


def grade_single(benchmark, directory, seed, root, settings, dataset, finish_reasons, full):
    samples = directory / f"seed_{seed}.jsonl"
    graded = directory / f"seed_{seed}.graded.json"
    log_progress(f"{benchmark} seed={seed}: generation complete; grading {len(finish_reasons)} responses")
    environment = dict(os.environ, CUDA_VISIBLE_DEVICES="", OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1")
    subprocess.run([sys.executable, "-m", "opd.mopd", "grade", "--benchmark", benchmark,
                    "--samples", str(samples), "--output", str(graded), "--project-root", str(root)],
                   check=True, env=environment)
    metrics = json.loads(graded.read_text())
    metrics.update(dataset_manifest=json.loads(dataset.with_suffix(".manifest.json").read_text()),
                   seed=seed, temperature=settings["temperature"], episodes=len(finish_reasons), full_coverage=full,
                   response_length=settings["response_length"], decoding=settings, **truncation_metrics(finish_reasons))
    metrics["columns"] = paper_columns(benchmark, metrics, full=full)
    write_json(directory / f"seed_{seed}.json", metrics)
    return metrics


def report_entry(benchmark, runs, args, seconds):
    seeds = [run["seed"] for run in runs]
    entry = {"seeds": seeds, "runs": runs, "seconds": seconds}
    if not runs or any("columns" not in run for run in runs):
        return {**entry, "status": "ungraded_shard" if runs else "skipped_empty_shard", "full_coverage": False}
    columns = {key: {"mean": float(np.mean([run["columns"][key] for run in runs])),
                     "std": float(np.std([run["columns"][key] for run in runs], ddof=1)) if len(runs) > 1 else None}
               for key in runs[0]["columns"]}
    full = all(run["full_coverage"] for run in runs)
    return {**entry, "columns_percent": columns, "full_coverage": full,
            "agentrl_paper_protocol": benchmark in AGENT_DOMAINS and seeds == list(range(8)) and full
                and all(run["temperature"] == .4 for run in runs)
                and args.max_env_steps is None and args.agent_response_length == 512}


def save_report(output, report):
    write_json(output / "report.json", report)
    with (output / "table.csv").open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["benchmark", "metric", "mean_percent", "std_percent", "seeds", "full_coverage"])
        for name, entry in report.items():
            for metric, values in entry.get("columns_percent", {}).items():
                writer.writerow([name, metric, values["mean"], values["std"], len(entry["seeds"]), entry["full_coverage"]])


def evaluate_suite(backend, args, output, benchmarks, benchmark_seeds, *, env_cache=None):
    """The same datasets, trajectories, graders and aggregation for eval/validation."""
    report = {}
    for index, benchmark in enumerate(benchmarks, start=1):
        started = time.perf_counter()
        seeds = benchmark_seeds[benchmark]
        directory = output / benchmark
        directory.mkdir()
        settings = decoding_settings(benchmark, args)
        log_progress(f"Benchmark {index}/{len(benchmarks)}: {benchmark}; seeds={seeds}; "
                     f"temperature={settings['temperature']}; max_output_tokens={settings['response_length']}")
        evaluate = evaluate_agent if benchmark in AGENT_DOMAINS else evaluate_single
        kwargs = {"env_cache": env_cache} if benchmark in AGENT_DOMAINS and env_cache is not None else {}
        runs = evaluate(benchmark, backend, args, directory, seeds, **kwargs)
        report[benchmark] = report_entry(benchmark, runs, args, time.perf_counter() - started)
        save_report(output, report)
        print(json.dumps({benchmark: report[benchmark].get("columns_percent", {})}), flush=True)
    return report


class EvaluationJob:
    """Own the Ray session, retriever and evaluation pools for one job only."""

    def __init__(self, args, selections, *, batch=False):
        self.args, self.selections, self.batch = args, selections, batch
        self.env_cache = EvaluationEnvCache()
        self.ray_owned = False
        self.retriever = None

    def start(self):
        from opd.runtime import ray_environment

        tpu = is_tpu()

        active = []
        for selected, names in self.selections:
            _, b_seeds = resolve_eval_seed_schedule(selected, names)
            for b in names:
                if has_shard_work(b, b_seeds[b], selected):
                    active.append((b, selected))
        benchmarks = {b for b, _ in active}
        if "searchqa" in benchmarks:
            from opd.training.services import RetrieverService
            options = {"faiss_gpu": False} if tpu else {}
            self.retriever = RetrieverService(Path(self.args.project_root), self.args.search_url, **options).start()
            if self.retriever.url != self.args.search_url:
                self.args.search_url = self.retriever.url
                for selected, names in self.selections:
                    if "searchqa" in names and hasattr(selected, "search_url"):
                        selected.search_url = self.retriever.url
        gpu_workers = not tpu and (self.args.gpus > 1 or self.batch)
        if benchmarks & AGENT_DOMAINS or gpu_workers:
            import ray
            if ray.is_initialized():
                raise RuntimeError("Evaluation requires its own Ray session")
            cpus = evaluation_pool_cpus((b, agent_config(b, selected))
                for b, selected in active if b in CACHED_BENCHMARKS)
            self.ray_owned = True
            ray.init(address="local", num_cpus=max(32, cpus + self.args.gpus + 4),
                     num_gpus=self.args.gpus if gpu_workers else 0,
                     include_dashboard=False, object_store_memory=4 * 1024**3,
                     _temp_dir=ray_job_temp_dir(), runtime_env={"env_vars": ray_environment()})
        return self

    def close(self):
        try:
            self.env_cache.close()
        finally:
            try:
                if self.ray_owned:
                    import ray
                    self.ray_owned = False
                    ray.shutdown()
            finally:
                if self.retriever:
                    self.retriever.close()
                    self.retriever = None


def sync_tpu_shards(directory, rank, world, *, failed, timeout=None):
    """Keep the TPU slice alive until all hosts finish this evaluation."""
    if timeout is None:
        timeout = int(os.environ.get("OPD_TPU_SYNC_TIMEOUT", "7200"))
    root = Path(directory)
    root.mkdir(parents=True, exist_ok=True)
    suffix = "failed" if failed else "done"
    (root / f"rank_{rank}.{suffix}").touch(exist_ok=False)
    if failed:
        return
    deadline = time.monotonic() + timeout
    while True:
        try:
            list(root.iterdir())
        except OSError:
            pass
        missing = []
        for peer in range(world):
            if (root / f"rank_{peer}.failed").is_file():
                raise RuntimeError(f"TPU evaluation failed on rank {peer} ({root})")
            if not (root / f"rank_{peer}.done").is_file():
                missing.append(peer)
        if not missing:
            return
        if time.monotonic() >= deadline:
            (root / f"rank_{rank}.failed").touch()
            raise TimeoutError(f"TPU teardown timed out waiting for ranks {missing} in {root}")
        time.sleep(2)


def run(args, benchmarks, model, *, job=None):

    # Every benchmark uses the same selection. Keep the resolved count/list in
    # config.json, including when an explicit --seeds list overrides the count.
    seeds, benchmark_seeds = resolve_eval_seed_schedule(args, benchmarks)
    args.batch_size = search_batch_size(args)
    args.benchmarks = benchmarks
    configure_paths(args.project_root)

    configure_mopd_outputs(args)
    name = args.run_name
    output = Path(args.output_dir)
    output.mkdir(parents=True, exist_ok=False)
    print(f"Run: {name}\nResults: {output}", flush=True)
    write_json(output / "status.json", {"status": "running"})
    owned_job = job is None
    job = job or EvaluationJob(args, [(args, benchmarks)])
    failure, backend = None, None
    started = time.perf_counter()
    tpu = False
    try:
        tpu = is_tpu()
        if owned_job and tpu:
            job.start()
        if tpu:
            tp, dp, ids = tpu_layout(args)
            parallelism = {"type": "tpu_data_parallel", "tensor_parallel_size": tp, "local_replicas": dp,
                           "device_indexes": ids, "shard_index": args.shard_index, "shard_world": args.shard_world}
        else:
            parallelism = {"type": "question_data_parallel", "replicas": args.gpus, "tensor_parallel_size": 1}
        canonical_model = (os.environ.get("OPD_CANONICAL_MODEL") or str(model)) if tpu else str(model)
        write_json(output / "config.json", {**vars(args), "run_name": name, "output_dir": str(output),
                                          "model": str(canonical_model), "benchmarks": benchmarks,
                                          "benchmark_seeds": benchmark_seeds,
                                          "parallelism": parallelism,
                                          "benchmark_batch_sizes": {benchmark: args.batch_size if benchmark == "searchqa" else "all"
                                                                    for benchmark in benchmarks},
                                          "benchmark_seed_batching": {b: seed_batching(b, benchmark_seeds[b]) for b in benchmarks},
                                          "benchmark_decoding": {benchmark: decoding_settings(benchmark, args) for benchmark in benchmarks},
                                          "agentrl_commit": AGENTRL_COMMIT, "enable_thinking": False})
        if owned_job and not tpu:
            job.start()
        if (tpu and getattr(args, "shard_world", 1) > 1) or any(has_shard_work(b, benchmark_seeds[b], args) for b in benchmarks):
            log_progress(f"Loading inference backend: {model}")
            backend = InferenceBackend(model, args)
        evaluate_suite(backend, args, output, benchmarks, benchmark_seeds, env_cache=job.env_cache)
    except BaseException as error:
        failure = f"{type(error).__name__}: {error}"
        raise
    finally:
        cleanup_errors = []
        if tpu and args.shard_world > 1 and args.sync_dir:
            try:
                sync_tpu_shards(args.sync_dir, args.shard_index, args.shard_world, failed=failure is not None)
            except Exception as error:
                cleanup_errors.append(str(error))
        if backend is not None:
            try:
                backend.close()
            except Exception as error:
                cleanup_errors.append(str(error))
        if owned_job:
            try:
                job.close()
            except Exception as error:
                cleanup_errors.append(str(error))
        write_json(output / "status.json", {"status": "failed" if failure or cleanup_errors else "completed", "error": failure,
                                           "cleanup_errors": cleanup_errors, "seconds": time.perf_counter() - started})
        if cleanup_errors and not failure:
            raise RuntimeError(f"Inference cleanup failed: {cleanup_errors}")
    return output
