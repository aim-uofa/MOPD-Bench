"""Check pooled request identity through both DP paths and per-seed artifacts."""

import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from opd.benchmarks import datasets, eval_runner
from opd.benchmarks.inference_dp import QuestionParallelPool
from opd.mopd import parser
from opd.training.validation import TrainingValidationBackend
from verl import DataProto


@pytest.mark.parametrize("benchmark", ["aime24", "aime25", "hmmt25"])
@pytest.mark.parametrize("num_seeds", [4, 8])
@pytest.mark.parametrize("backend_type", ["eval", "validation"])
def test_pooled_requests_keep_identity_and_seed_metrics(tmp_path, monkeypatch, benchmark, num_seeds, backend_type):
    import ray

    rows = [{"task_id": f"q{i}", "messages_json": json.dumps([{"role": "user", "content": str(i + 1)}]),
             "reference_json": json.dumps({"answer": i + 1})} for i in range(30)]
    path = tmp_path / "dataset.jsonl"
    path.with_suffix(".manifest.json").write_text('{"source": "test"}')
    monkeypatch.setattr(datasets, "prepare_dataset", lambda *args: path)
    monkeypatch.setattr(datasets, "read_records", lambda *args: rows)
    args = parser().parse_args(["eval", "--model", "/model", "--project-root", str(tmp_path), "--gpus", "8"])
    # Nonconsecutive evaluation seeds expose any accidental flattened indexing.
    seeds = [2, 5, 7, 11, 13, 17, 19, 23][:num_seeds]
    tokenizer = SimpleNamespace(pad_token_id=0,
        apply_chat_template=lambda messages, **kwargs: messages[0]["content"],
        encode=lambda text, **kwargs: [int(text)],
        decode=lambda tokens, **kwargs: f"{tokens[0]}:{tokens[1]}")
    submitted, shard_sizes, values = [], [], {}

    def outputs(prompts, request_seeds):
        submitted.extend((p[0], int(s)) for p, s in zip(prompts, request_seeds))
        return [SimpleNamespace(text=f"{p[0]}:{s}", token_ids=[p[0], int(s)], finish_reason="stop")
                for p, s in zip(prompts, request_seeds)]

    if backend_type == "eval":
        pool = QuestionParallelPool.__new__(QuestionParallelPool)

        def generate(prompts, request_seeds, length, temperature, stop, label):
            assert length == 16384 and temperature == .4 and stop is None
            shard_sizes.append(len(prompts))
            ref = len(values)
            values[ref] = outputs(prompts, request_seeds)
            return ref

        pool.actors = [SimpleNamespace(generate=SimpleNamespace(remote=generate)) for _ in range(8)]
        monkeypatch.setattr(ray, "wait", lambda refs, **kwargs: ([refs[-1]], refs[:-1]))
        monkeypatch.setattr(ray, "get", lambda ref: values[ref])
        backend = eval_runner.InferenceBackend.__new__(eval_runner.InferenceBackend)
        backend.pool, backend.tokenizer = pool, tokenizer
    else:
        def generate_validation(batch):
            # This is the dense RPC before the real worker group splits by GPU.
            assert len(batch) == 30 * num_seeds
            shard_sizes.extend([len(batch) // 8] * 8)
            generated = outputs(batch.non_tensor_batch["raw_prompt_ids"], batch.non_tensor_batch["validation_seed"])
            return DataProto.from_dict(non_tensors={
                "response_token_ids": np.array([o.token_ids for o in generated], dtype=object),
                "finish_reason": np.full(len(generated), "stop", dtype=object)})

        workers = SimpleNamespace(world_size=8, generate_validation=generate_validation)
        backend = TrainingValidationBackend(workers, tokenizer, args)

    def grade(command, **kwargs):
        samples = Path(command[command.index("--samples") + 1])
        seed = int(samples.stem.removeprefix("seed_"))
        # All pooled samples must already be durable before any grader runs.
        assert all((samples.parent / f"seed_{s}.jsonl").is_file() for s in seeds)
        records = [json.loads(line) for line in samples.read_text().splitlines()]
        assert [r["task_id"] for r in records] == [f"q{i}" for i in range(30)]
        assert all(r["seed"] == seed and r["sampling_seed"] == seed + i
                   and r["response"] == f"{i + 1}:{seed + i}" for i, r in enumerate(records))
        Path(command[command.index("--output") + 1]).write_text(json.dumps({"accuracy": seed / 100}))

    monkeypatch.setattr(eval_runner.subprocess, "run", grade)
    report = eval_runner.evaluate_suite(backend, args, tmp_path, [benchmark], {benchmark: seeds})
    assert shard_sizes == [30 * num_seeds // 8] * 8  # 15 or 30 questions per GPU in one call.
    assert sorted(submitted) == sorted((i + 1, seed + i) for seed in seeds for i in range(30))
    assert [run["seed"] for run in report[benchmark]["runs"]] == seeds
    assert all(run["episodes"] == 30 for run in report[benchmark]["runs"])
    column = report[benchmark]["columns_percent"]["accuracy"]
    assert column["mean"] == pytest.approx(np.mean(seeds))
    assert column["std"] == pytest.approx(np.std(seeds, ddof=1))
    assert json.loads((tmp_path / "report.json").read_text()) == report
