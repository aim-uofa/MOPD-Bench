"""Optional held-out validation using the live student's existing rollout workers."""

import json
import os
from pathlib import Path
import random
import time
from types import SimpleNamespace

import numpy as np

from opd.benchmarks.catalog import expand_benchmarks
from opd.benchmarks.eval_runner import (InferenceBackend, POOLED_SEED_BENCHMARKS, SINGLE_RESPONSE_LENGTH,
    decoding_settings, evaluate_suite, log_progress, search_batch_size, seed_batching)

REPEATED_BENCHMARKS = POOLED_SEED_BENCHMARKS


def validation_args(args, routes):
    if not getattr(args, "val_every", None):
        return None
    benchmarks = expand_benchmarks(args.val_benchmarks or [route.domain for route in routes])
    if os.environ.get("OPD_VAL_SEARCH_BATCH_SIZE"):
        val_bs = int(os.environ["OPD_VAL_SEARCH_BATCH_SIZE"])
    elif os.environ.get("MOPD_TPU_NUM_HOSTS"):
        val_bs = 32 * max(1, int(os.environ["MOPD_TPU_NUM_HOSTS"]))
    else:
        val_bs = 32 * args.gpus
    return SimpleNamespace(project_root=args.project_root, benchmarks=benchmarks, gpus=args.gpus,
        batch_size=val_bs, prompt_length=8192, response_length=None,
        agent_response_length=args.agent_response_length, temperature=.4,
        max_env_steps=args.max_env_steps, search_url=args.search_url, limit=args.val_limit)


def validation_seeds(benchmarks):
    return {name: list(range(8 if name in REPEATED_BENCHMARKS else 1)) for name in benchmarks}


def should_validate(step, last_step, interval):
    # Match the reference trainer: periodic validation and the final update,
    # once if both coincide. No pre-training validation is implicitly added.
    return bool(interval and (step % interval == 0 or step == last_step))


class TrainingValidationBackend(InferenceBackend):
    """Collector-compatible facade; RayWorkerGroup does question-level DP.

    The facade has world_size=1 because it handles padding internally. Dense
    RPC batches are bounded to 32 questions/GPU; returned answers are ragged.
    No extra model is loaded, and no teacher scoring or optimizer is called.
    """

    def __init__(self, workers, tokenizer, args):
        self.workers, self.tokenizer = workers, tokenizer
        self.prompt_length = args.prompt_length
        self.response_length = args.response_length if args.response_length is not None else SINGLE_RESPONSE_LENGTH
        self.temperature, self.seed = args.temperature, 0
        self.progress_label, self.generation_round = "validation", 0

    def generate(self, prompt_ids, *, stop=None, request_seeds=None):
        import torch
        from verl import DataProto
        from verl.protocol import pad_dataproto_to_divisor, unpad_dataproto
        from verl.utils.model import compute_position_id_with_mask

        request_seeds = ([(self.seed + i) % 2**32 for i in range(len(prompt_ids))]
                         if request_seeds is None else request_seeds)
        if len(request_seeds) != len(prompt_ids):
            raise ValueError("Every validation prompt needs its own seed")
        self.generation_round += 1
        label = f"{self.progress_label} round={self.generation_round}"
        outputs = []
        batch_size = 32 * self.workers.world_size
        for offset in range(0, len(prompt_ids), batch_size):
            prompts = prompt_ids[offset:offset + batch_size]
            width = max(map(len, prompts))
            ids = torch.full((len(prompts), width), self.tokenizer.pad_token_id, dtype=torch.long)
            mask = torch.zeros_like(ids)
            raw = np.empty(len(prompts), dtype=object)
            for i, prompt in enumerate(prompts):
                raw[i] = list(prompt)
                ids[i, -len(prompt):] = torch.tensor(prompt)
                mask[i, -len(prompt):] = 1
            batch = DataProto.from_dict(tensors={"input_ids": ids, "attention_mask": mask,
                    "position_ids": compute_position_id_with_mask(mask)},
                non_tensors={"raw_prompt_ids": raw,
                    "validation_seed": np.asarray(request_seeds[offset:offset + len(prompts)], dtype=np.int64)},
                meta_info={"validate": True, "do_sample": self.temperature > 0, "stop": stop,
                    "validation_settings": {"response_length": self.response_length,
                        "prompt_length": width, "temperature": self.temperature}})
            padded, padding = pad_dataproto_to_divisor(batch, self.workers.world_size)
            result = unpad_dataproto(self.workers.generate_validation(padded), padding)
            for tokens, reason in zip(result.non_tensor_batch["response_token_ids"],
                                      result.non_tensor_batch["finish_reason"]):
                outputs.append(SimpleNamespace(token_ids=tokens, finish_reason=reason,
                    text=self.tokenizer.decode(tokens, skip_special_tokens=True)))
            log_progress(f"{label}: validation generated={len(outputs)}/{len(prompt_ids)} prompts")
        return outputs

    def close(self):
        # The training runner owns workers and their model/optimizer lifecycle.
        pass


def run_validation(workers, tokenizer, args, step, output, *, env_cache=None):
    import torch
    from opd.training.runner import write_json

    directory = Path(output) / "validation" / f"global_step_{step}"
    directory.mkdir(parents=True, exist_ok=False)
    seeds = validation_seeds(args.benchmarks)
    write_json(directory / "config.json", {**vars(args), "step": step, "policy": "current_student",
        "benchmark_seeds": seeds, "parallelism": {"type": "question_data_parallel", "replicas": workers.world_size,
                                                   "tensor_parallel_size": 1},
        "benchmark_batch_sizes": {b: search_batch_size(args) if b == "searchqa" else "all" for b in args.benchmarks},
        "benchmark_seed_batching": {b: seed_batching(b, seeds[b]) for b in args.benchmarks},
        "benchmark_decoding": {b: decoding_settings(b, args) for b in args.benchmarks}})
    write_json(directory / "status.json", {"status": "running", "step": step})
    started, failure = time.perf_counter(), None
    python_rng, numpy_rng = random.getstate(), np.random.get_state()
    try:
        log_progress(f"Training validation after update {step}; results={directory}")
        # Graders/envs must not consume the training driver's random streams.
        with torch.random.fork_rng(devices=[]):
            kwargs = {"env_cache": env_cache} if env_cache is not None else {}
            report = evaluate_suite(TrainingValidationBackend(workers, tokenizer, args), args,
                                    directory, args.benchmarks, seeds, **kwargs)
    except BaseException as error:
        failure = f"{type(error).__name__}: {error}"
        raise
    finally:
        random.setstate(python_rng)
        np.random.set_state(numpy_rng)
        seconds = time.perf_counter() - started
        write_json(directory / "status.json", {"status": "failed" if failure else "completed",
            "step": step, "seconds": seconds, "error": failure})
    metrics = {"phase": "validation", "step": step, "time/validation": seconds,
               "results": str(directory), "benchmarks": {b: {"seeds": entry["seeds"],
                   "columns_percent": entry["columns_percent"], "seconds": entry["seconds"],
                   "full_coverage": entry["full_coverage"]} for b, entry in report.items()}}
    with (Path(output) / "metrics.jsonl").open("a") as stream:
        stream.write(json.dumps(metrics, allow_nan=False) + "\n")
    print(json.dumps(metrics), flush=True)
    return metrics
