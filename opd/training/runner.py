"""Unified on-policy rollout and distillation loop for all methods, using verl's real worker groups."""

import json
import math
import os
import random
import time
import uuid
from pathlib import Path

import numpy as np
import pandas as pd
import ray
import torch
from omegaconf import OmegaConf

from verl import DataProto
from verl.protocol import pad_dataproto_to_divisor
from verl.single_controller.ray import RayClassWithInitArgs, RayResourcePool, RayWorkerGroup

from opd.runtime import CODE_ROOT, configure_paths, ray_environment, ray_job_temp_dir, within_workspace


def json_value(value):
    if isinstance(value, dict):
        return {str(k): json_value(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_value(v) for v in value]
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, torch.Tensor):
        return value.detach().cpu().tolist()
    return value


def write_json(path, value):
    Path(path).write_text(json.dumps(json_value(value), ensure_ascii=False, indent=2, allow_nan=False) + "\n")


def _object_array(items):
    array = np.empty(len(items), dtype=object)
    array[:] = items
    return array


def make_prompt_batch(frame, indices, validate=False):
    rows = frame.iloc[indices].to_dict("records")
    non_tensors = {
        "raw_prompt": _object_array([row.get("prompt", [{"role": "user", "content": ""}]) for row in rows]),
        "data_source": _object_array([row.get("data_source", "unknown") for row in rows]),
        "env_kwargs": _object_array([row.get("env_kwargs", {}) for row in rows]),
        "dataset_index": _object_array(list(map(int, indices))),
        "episode_valid": _object_array([True] * len(rows)),
    }
    return DataProto.from_dict(
        tensors={"input_ids": torch.zeros((len(rows), 1), dtype=torch.long)},
        non_tensors=non_tensors,
        meta_info={"validate": validate, "do_sample": not validate},
    )


def episode_metrics(batch, benchmark):
    from opd.benchmarks.evaluation import aggregate_summaries, summarize_batch
    return aggregate_summaries([summarize_batch(batch, benchmark=benchmark)], require_unique_tasks=False)


def dump_trajectories(path, batch, tokenizer, append=False):
    with Path(path).open("a" if append else "w") as stream:
        for i in range(len(batch)):
            if "episode_valid" in batch.non_tensor_batch and not batch.non_tensor_batch["episode_valid"][i]:
                continue
            mask = batch.batch["attention_mask"][i].bool()
            response_len = batch.batch["responses"].shape[-1]
            response_mask = mask[-response_len:]
            record = {key: json_value(values[i]) for key, values in batch.non_tensor_batch.items() if key in {"traj_uid", "uid", "turn_step", "data_source", "gamefile", "task_id", "episode_rewards", "episode_lengths", "tool_callings", "is_action_valid", "dataset_index", "episode_success", "episode_task_score", "finish_reason", "generated_tokens"}}
            record["input_token_ids"] = batch.batch["input_ids"][i][mask].tolist()
            record["response_token_ids"] = batch.batch["responses"][i][response_mask].tolist()
            record["response"] = tokenizer.decode(record["response_token_ids"], skip_special_tokens=False)
            stream.write(json.dumps(record, ensure_ascii=False) + "\n")


def _cleanup_owned_resources(envs, val_envs, retriever, *, ray_owned):
    """Try every owned resource; cleanup must not replace a training exception."""
    actions = []
    seen = set()
    for name, env in (("train_environment", envs), ("validation_environment", val_envs)):
        if env is not None and id(env) not in seen:
            seen.add(id(env))
            actions.append((name, lambda env=env: env.close() if hasattr(env, "close") else None))
    if ray_owned:
        actions.append(("ray", ray.shutdown))
    if retriever is not None:
        actions.append(("retriever", retriever.close))
    errors = []
    for name, close in actions:
        try:
            close()
        except BaseException as error:
            errors.append({"resource": name, "error": f"{type(error).__name__}: {error}"})
    return errors


def run(config):
    from opd.training.native_mopd import NATIVE_METHODS
    if config.actor_rollout_ref.opd.method in NATIVE_METHODS:
        raise ValueError("Native MOPD methods require scripts/mopd.sh train and explicit domain/teacher routes")
    from agent_system.environments import make_envs
    from agent_system.multi_turn_rollout.rollout_loop import TrajectoryCollector
    from opd.benchmarks import prepare_benchmark_data, validate_benchmark_assets
    from opd.config import validate_runtime_parameters
    from opd.training.worker import OPDWorker
    from verl.utils import hf_tokenizer

    validate_runtime_parameters(config)
    root = configure_paths(config.opd_run.root)
    validate_benchmark_assets(config.opd_run.benchmark, root, check_retriever=False, search_url=config.env.search.search_url)
    prepare_benchmark_data(config.opd_run.benchmark, root, config.opd_run.profile,
                           seed=config.opd_run.seed, train_batch_size=config.data.train_batch_size,
                           val_batch_size=config.data.val_batch_size, rollout_n=config.env.rollout.n)
    for key in ("train_files", "val_files"):
        path = Path(config.data[key])
        if not path.is_file():
            raise FileNotFoundError(f"Configured data.{key} is missing or is not a file: {path}; "
                                    "the configured dataset was not replaced with a default")
    seed = config.opd_run.seed
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    run_name = config.opd_run.run_name or f"{config.actor_rollout_ref.opd.method}_{config.opd_run.benchmark}_{Path(config.actor_rollout_ref.model.path).name}_{seed}_{time.strftime('%Y%m%d_%H%M%S')}_{uuid.uuid4().hex[:6]}"
    output = within_workspace(root / "results" / run_name, root)
    output.mkdir(parents=True, exist_ok=False)
    checkpoint_root = within_workspace(root / "checkpoints" / run_name, root)
    checkpoint_root.mkdir(parents=True, exist_ok=True)
    config.trainer.default_local_dir = str(checkpoint_root)
    OmegaConf.save(config, output / "config.yaml")
    write_json(output / "status.json", {"status": "running", "pid": os.getpid(), "run_name": run_name})
    started = time.perf_counter()
    envs = val_envs = None
    retriever = None
    ray_owned = False
    primary_error = None
    final_step = 0
    try:
        if config.opd_run.benchmark == "searchqa":
            from opd.training.services import RetrieverService
            retriever = RetrieverService(root, config.env.search.search_url)
            retriever.start()
        env_cpus = math.ceil((config.data.train_batch_size * config.env.rollout.n + config.data.val_batch_size) * config.env.resources_per_worker.num_cpus)
        if ray.is_initialized():
            raise RuntimeError("OPD runner requires its own Ray session; an existing session was not changed")
        # Also clean up a partially initialized session when ray.init raises.
        ray_owned = True
        ray.init(
            address="local",
            num_cpus=max(8, env_cpus + config.trainer.n_gpus_per_node + 4),
            num_gpus=config.trainer.n_gpus_per_node,
            object_store_memory=8 * 1024**3,
            include_dashboard=False,
            _temp_dir=ray_job_temp_dir(),
            runtime_env={"env_vars": ray_environment()},
        )
        pool = RayResourcePool(process_on_nodes=[config.trainer.n_gpus_per_node], use_gpu=True, max_colocate_count=1, name_prefix="opd_")
        worker_cls = RayClassWithInitArgs(ray.remote(OPDWorker), config=config.actor_rollout_ref, role="actor_rollout")
        workers = RayWorkerGroup(resource_pool=pool, ray_cls_with_init=worker_cls, device_name="cuda")
        workers.init_model()
        tokenizer = hf_tokenizer(config.actor_rollout_ref.model.path)
        collector = TrajectoryCollector(config, tokenizer, processor=None)
        envs, val_envs = make_envs(config)
        train_frame = pd.read_parquet(config.data.train_files)
        val_frame = pd.read_parquet(config.data.val_files)
        if config.opd_run.benchmark in {"alfworld", "webshop"} and len(val_frame) != config.data.val_batch_size:
            raise ValueError("Fixed-task ALFWorld/WebShop evaluation requires one row per validation environment; "
                             "validation parquet length must equal data.val_batch_size")
        cursor = 0
        start_step = 0
        if config.opd_run.resume:
            resume = within_workspace(config.opd_run.resume, root)
            workers.load_checkpoint(str(resume / "actor"), del_local_after_load=False)
            state = json.loads((resume / "runner.json").read_text())
            start_step, cursor = state["step"], state["cursor"]
        write_json(output / "initialization.json", {"seconds": time.perf_counter() - started, "verl_source": str(CODE_ROOT / "verl"), "train_rows": len(train_frame), "validation_rows": len(val_frame)})

        def evaluate(step):
            from opd.benchmarks.evaluation import aggregate_summaries, summarize_batch
            from opd.benchmarks.agentrl_protocol import SEARCH_EVAL_COUNTS
            size = int(config.data.val_batch_size)
            limit = len(val_frame) if config.opd_run.eval_limit is None else int(config.opd_run.eval_limit)
            if limit <= 0 or limit > len(val_frame):
                raise ValueError("Evaluation size must be positive and within the prepared validation dataset")
            start = time.perf_counter()
            summaries = []
            for offset in range(0, limit, size):
                valid_count = min(size, limit-offset)
                indices = np.arange(offset, offset+valid_count)
                if valid_count < size:
                    indices = np.concatenate((indices, np.full(size-valid_count, indices[-1])))
                batch = make_prompt_batch(val_frame, indices, validate=True)
                batch.non_tensor_batch["episode_valid"][valid_count:] = False
                batch.meta_info["do_sample"] = config.actor_rollout_ref.rollout.val_kwargs.do_sample
                result = collector.multi_turn_loop(batch, workers, val_envs, is_train=False)
                summaries.append(summarize_batch(result, benchmark=config.opd_run.benchmark))
                dump_trajectories(output / f"eval_step_{step}.jsonl", result, tokenizer, append=offset > 0)
            expected_sources = SEARCH_EVAL_COUNTS if config.opd_run.benchmark == "searchqa" and limit == 3125 else None
            metrics = aggregate_summaries(summaries, expected_episodes=limit, expected_source_counts=expected_sources, require_unique_tasks=True)
            metrics.update(step=step, phase="eval", seconds=time.perf_counter()-start)
            write_json(output / f"eval_step_{step}.json", metrics)
            print(json.dumps(metrics), flush=True)
            return metrics

        final_step = start_step
        if config.opd_run.command == "eval":
            evaluate(start_step)
        else:
            order = np.random.default_rng(seed).permutation(len(train_frame))
            for step in range(start_step + 1, config.trainer.total_training_steps + 1):
                size = int(config.data.train_batch_size)
                indices = order[np.arange(cursor, cursor + size) % len(order)]
                cursor += size
                start = time.perf_counter()
                result = collector.multi_turn_loop(make_prompt_batch(train_frame, indices), workers, envs, is_train=True)
                rollout_time = time.perf_counter() - start
                metrics = episode_metrics(result, config.opd_run.benchmark)
                rlen = result.batch["responses"].shape[-1]
                result.batch["response_mask"] = result.batch["attention_mask"][:, -rlen:].clone()
                batch, padding = pad_dataproto_to_divisor(result, workers.world_size)
                if padding:
                    batch.batch["response_mask"][-padding:] = 0
                scores = workers.score_batch(batch)
                scoring_metrics = scores.meta_info.pop("scoring_metrics", {})
                batch = batch.union(scores)
                update = workers.update_opd(batch)
                final_step = step
                update_metrics = update.meta_info["metrics"]
                # Workers reduce metrics before DataProto keeps rank 0 metadata.
                update_metrics = {key: float(np.mean(value)) if isinstance(value, (list, tuple)) else value for key, value in update_metrics.items()}
                scoring_metrics = {key: float(np.max(value)) if isinstance(value, (list, tuple)) else value for key, value in scoring_metrics.items()}
                metrics.update(update_metrics)
                metrics.update(scoring_metrics)
                metrics.update(step=step, phase="train", **{"time/rollout": rollout_time, "sampled_dataset_indices": indices.tolist()})
                dump_trajectories(output / f"train_step_{step}.jsonl", result, tokenizer)
                with (output / "metrics.jsonl").open("a") as stream:
                    stream.write(json.dumps(json_value(metrics), allow_nan=False) + "\n")
                print(json.dumps(json_value(metrics)), flush=True)
                if config.opd_run.save and (step % config.trainer.save_freq == 0 or step == config.trainer.total_training_steps):
                    destination = checkpoint_root / f"global_step_{step}"
                    checkpoint_started = time.perf_counter()
                    # Retain the last recoverable checkpoint until all new files
                    # and runner metadata have been written successfully.
                    workers.save_checkpoint(str(destination / "actor"), None, step, max_ckpt_to_keep=None)
                    write_json(destination / "runner.json", {"step": step, "cursor": cursor, "seed": seed})
                    OmegaConf.save(config, destination / "run_config.yaml")
                    from opd.training.checkpoints import prune_completed_checkpoints
                    pruned = prune_completed_checkpoints(checkpoint_root, config.trainer.max_actor_ckpt_to_keep)
                    write_json(output / "checkpoint.json", {"checkpoint": str(destination), "hf_model": str(destination / "actor/huggingface"),
                                                           "seconds": time.perf_counter() - checkpoint_started,
                                                           "pruned": list(map(str, pruned))})
                if config.opd_run.eval_after and step % config.trainer.test_freq == 0:
                    evaluate(step)
            if config.opd_run.eval_after and final_step % config.trainer.test_freq:
                evaluate(final_step)
    except BaseException as error:
        primary_error = error
        raise
    finally:
        cleanup_errors = _cleanup_owned_resources(envs, val_envs, retriever, ray_owned=ray_owned)
        status = {"status": "failed" if primary_error is not None or cleanup_errors else "completed",
                  "step": final_step, "seconds": time.perf_counter() - started,
                  "cleanup_errors": cleanup_errors}
        if primary_error is not None:
            status["error"] = f"{type(primary_error).__name__}: {primary_error}"
        elif cleanup_errors:
            status["error"] = "Owned resource cleanup failed"
        try:
            write_json(output / "status.json", status)
        except BaseException as status_error:
            if primary_error is None:
                raise
            # A filesystem failure cannot hide the original training traceback.
            print(f"Could not write final status: {type(status_error).__name__}: {status_error}", flush=True)
        if cleanup_errors and primary_error is None:
            raise RuntimeError("Owned resource cleanup failed: " + json.dumps(cleanup_errors))
    return output
