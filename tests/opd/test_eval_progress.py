"""Evaluation batching, progress and output identities without a GPU."""

import json
from pathlib import Path
from types import SimpleNamespace
import sys

import numpy as np
import pytest

from opd.benchmarks import eval_runner
from opd.benchmarks.catalog import DOMAIN_BENCHMARKS
from opd.mopd import parser


@pytest.mark.parametrize("seed_options,seeds", [
    ([], [0]),
    (["--num-seeds", "8"], list(range(8))),
    (["--num-seeds", "1"], [0]),
    (["--num-seeds", "8", "--seeds", "2,9"], [2, 9]),
])
@pytest.mark.parametrize("gpus", [1, 8])
def test_all_benchmarks_share_seed_selection_and_record_it(tmp_path, monkeypatch, seed_options, seeds, gpus):
    import ray
    from opd.training import services

    monkeypatch.setattr(eval_runner, "is_tpu", lambda: False)

    args = parser().parse_args(["eval", "--model", "/model", "--project-root", str(tmp_path),
                               "--run-name", "seed-test", "--gpus", str(gpus), *seed_options])
    if not seed_options:
        assert args.num_seeds == 1
    benchmarks = [name for names in DOMAIN_BENCHMARKS.values() for name in names]
    calls = []
    service = SimpleNamespace(close=lambda: None)
    service.start = lambda: service
    monkeypatch.setattr(services, "RetrieverService", lambda *args: service)
    monkeypatch.setattr(ray, "is_initialized", lambda: False)
    monkeypatch.setattr(ray, "init", lambda **kwargs: None)
    monkeypatch.setattr(ray, "shutdown", lambda: None)
    monkeypatch.setattr(eval_runner, "configure_paths", lambda root: Path(root))
    monkeypatch.setattr(eval_runner, "InferenceBackend", lambda *args: SimpleNamespace(close=lambda: None))

    def evaluate(benchmark, backend, args, directory, actual_seeds, **kwargs):
        assert actual_seeds == seeds
        calls.append(benchmark)
        return [{"seed": seed, "columns": {"score": float(seed)}, "full_coverage": True,
                 "temperature": args.temperature} for seed in actual_seeds]

    monkeypatch.setattr(eval_runner, "evaluate_agent", evaluate)
    monkeypatch.setattr(eval_runner, "evaluate_single", evaluate)
    output = eval_runner.run(args, benchmarks, Path("/model"))
    assert calls == benchmarks and len(calls) == 14
    saved = json.loads((output / "config.json").read_text())
    assert saved["seeds"] == seeds and saved["num_seeds"] == len(seeds)
    assert saved["batch_size"] == saved["benchmark_batch_sizes"]["searchqa"] == 32 * gpus
    assert saved["benchmark_seed_batching"] == {
        b: "pooled" if b in eval_runner.POOLED_SEED_BENCHMARKS and len(seeds) > 1 else "sequential" for b in benchmarks}
    assert all(settings["temperature"] == .4 for settings in saved["benchmark_decoding"].values())
    assert saved["benchmark_decoding"]["searchqa"]["prompt_truncation"] == "left"
    for benchmark in benchmarks:
        expected_length = 512 if benchmark in eval_runner.AGENT_DOMAINS else 16384
        assert saved["benchmark_decoding"][benchmark]["response_length"] == expected_length
    report = json.loads((output / "report.json").read_text())
    for benchmark, entry in report.items():
        assert entry["seeds"] == seeds and len(entry["runs"]) == len(seeds)
        assert entry["columns_percent"]["score"]["mean"] == pytest.approx(sum(seeds) / len(seeds))
        assert (entry["columns_percent"]["score"]["std"] is None) == (len(seeds) == 1)
        assert entry["agentrl_paper_protocol"] == (benchmark in eval_runner.AGENT_DOMAINS and seeds == list(range(8)))


@pytest.mark.parametrize("value", ["0", "-1", "1.5", "abc"])
def test_evaluation_seed_count_requires_positive_integer(value):
    with pytest.raises(SystemExit):
        parser().parse_args(["eval", "--model", "/model", "--num-seeds", value])


@pytest.mark.parametrize("benchmark", [name for domain, names in DOMAIN_BENCHMARKS.items()
                                       if domain not in eval_runner.AGENT_DOMAINS for name in names])
@pytest.mark.parametrize("limit", [None, 3])
@pytest.mark.parametrize("overrides", [[], ["--temperature", "0", "--response-length", "128"]])
def test_single_turn_submits_full_selection_per_seed(tmp_path, monkeypatch, capsys, benchmark, limit, overrides):
    from opd.benchmarks import datasets
    # Import the writer before replacing vLLM; no model or Ray session is started.
    from opd.training import runner  # noqa: F401

    rows = [{"task_id": str(i), "messages_json": json.dumps([{"role": "user", "content": str(i)}]),
             "reference_json": json.dumps({"answer": str(i)})} for i in range(5)]
    count = len(rows) if limit is None else limit
    path = tmp_path / "data.jsonl"
    path.with_suffix(".manifest.json").write_text('{"source": "test"}')
    monkeypatch.setattr(datasets, "prepare_dataset", lambda *args: path)
    monkeypatch.setattr(datasets, "read_records", lambda *args: rows)
    monkeypatch.setitem(sys.modules, "vllm", SimpleNamespace(SamplingParams=SimpleNamespace))
    calls = []

    class Tokenizer:
        def apply_chat_template(self, messages, **kwargs):
            return messages[0]["content"]

        def encode(self, text, **kwargs):
            return [int(text)]

    class LLM:
        def generate(self, prompts, params, use_tqdm):
            calls.append((prompts, params))
            # Exercise the actual bar factory and non-TTY stderr. Like vLLM,
            # pass a default description which the benchmark context replaces.
            assert not sys.stderr.isatty()
            with use_tqdm(prompts, desc="Rendering prompts") as rendering:
                assert rendering.disable
                assert list(rendering) == prompts
            with use_tqdm(total=len(prompts), desc="Processed prompts", dynamic_ncols=True) as bar:
                outputs = []
                for prompt, param in zip(prompts, params):
                    token = prompt["prompt_token_ids"][0]
                    outputs.append(SimpleNamespace(outputs=[SimpleNamespace(
                        text=f"{token}:{param.seed}", token_ids=[token], finish_reason="length" if token == 0 else "stop")]))
                    bar.update(1)
                return outputs

    def grade(command, **kwargs):
        # Read the real generated JSONL before grading.
        assert command[command.index("--benchmark") + 1] == benchmark
        sample_path = command[command.index("--samples") + 1]
        with open(sample_path) as stream:
            records = [json.loads(line) for line in stream]
        seed = int(Path(sample_path).stem.removeprefix("seed_"))
        assert [record["task_id"] for record in records] == [str(i) for i in range(count)]
        assert [r["seed"] for r in records] == [seed] * count
        assert [r["sampling_seed"] for r in records] == [seed + i for i in range(count)]
        assert all(r["response"] == f"{r['reference']['answer']}:{seed + i}" for i, r in enumerate(records))
        Path(command[command.index("--output") + 1]).write_text('{"accuracy": 1.0}')

    monkeypatch.setattr(eval_runner.subprocess, "run", grade)
    backend = eval_runner.InferenceBackend.__new__(eval_runner.InferenceBackend)
    backend.llm, backend.tokenizer = LLM(), Tokenizer()
    args = parser().parse_args(["eval", "--model", "/model", "--project-root", str(tmp_path), "--batch-size", "2", *overrides])
    args.limit = limit
    results = eval_runner.evaluate_single(benchmark, backend, args, tmp_path, [0, 7])

    # Even an explicitly small --batch-size must not split single-turn tasks.
    pooled = benchmark in eval_runner.POOLED_SEED_BENCHMARKS
    assert [len(prompts) for prompts, _ in calls] == ([2 * count] if pooled else [count, count])
    expected_seeds = [list(range(count)), list(range(7, 7 + count))]
    assert [[p.seed for p in params] for _, params in calls] == ([sum(expected_seeds, [])] if pooled else expected_seeds)
    expected_length = 128 if overrides else 16384
    assert all(p.n == 1 and p.max_tokens == expected_length and p.temperature == (0 if overrides else .4)
               and p.top_p == 1 and p.top_k == -1 for _, params in calls for p in params)
    assert all(result["episodes"] == count and result["columns"] == {"accuracy": 100} for result in results)
    assert all(result["full_coverage"] == (limit is None) for result in results)
    assert all(result["response_length"] == expected_length and result["truncated_responses"] == 1
               and result["truncation_rate"] == pytest.approx(1 / count) for result in results)
    captured = capsys.readouterr()
    assert captured.out.count(f"completed={2 * count}/{2 * count};" if pooled else f"completed={count}/{count};") == (1 if pooled else 2)
    assert captured.out.count(f"generation complete; grading {count} responses") == 2
    assert f"{benchmark} {'seeds=0,7' if pooled else 'seed=7'} batch=1/1 round=1" in captured.err
    assert "100%" in captured.err and (f"{2 * count}/{2 * count}" if pooled else f"{count}/{count}") in captured.err


@pytest.mark.parametrize("benchmark,gpus,batch_size,limit,counts,valid_counts", [
    ("searchqa", 1, None, 65, [32, 32, 32], [32, 32, 1]),
    ("searchqa", 2, None, 65, [64, 64], [64, 1]),
    ("searchqa", 8, None, 265, [256, 256], [256, 9]),
    ("searchqa", 8, 32, 65, [32, 32, 32], [32, 32, 1]),
    ("searchqa", 8, None, 3, [3], [3]),
    ("alfworld", 8, None, None, [140], [140]),
    ("webshop", 8, None, None, [128], [128]),
])
def test_agent_batching_keeps_search_bounded_and_other_domains_whole(
        tmp_path, monkeypatch, benchmark, gpus, batch_size, limit, counts, valid_counts):
    import pandas as pd
    from agent_system import environments
    from agent_system.multi_turn_rollout import rollout_loop
    from opd import benchmarks
    from opd.benchmarks import evaluation
    from opd.training import runner

    args = parser().parse_args(["eval", "--model", "/model", "--project-root", str(tmp_path),
                               "--gpus", str(gpus), *(["--batch-size", str(batch_size)] if batch_size else [])])
    args.limit = limit
    count = sum(valid_counts)
    monkeypatch.setattr(pd, "read_parquet", lambda *args: pd.DataFrame({"data_source": [benchmark] * count}))
    monkeypatch.setattr(benchmarks, "validate_benchmark_assets", lambda *args, **kwargs: None)
    monkeypatch.setattr(benchmarks, "prepare_benchmark_data", lambda *args, **kwargs: None)
    closed, batches, valid = [], [], []

    def make_envs(config):
        assert config.data.val_batch_size == counts[0]
        return (SimpleNamespace(close=lambda: closed.append("train")),
                SimpleNamespace(close=lambda: closed.append("eval")))

    def collect(batch, backend, env, is_train):
        assert not is_train
        assert backend.temperature == .4 and backend.response_length == 512
        batches.append(len(batch))
        mask = batch.non_tensor_batch["episode_valid"].astype(bool)
        valid.append(batch.non_tensor_batch["dataset_index"][mask].tolist())
        if benchmark == "searchqa":
            assert batch.meta_info["evaluation_request_seeds"] == [7 + int(i) for i in batch.non_tensor_batch["dataset_index"]]
        reasons = np.where(mask, "stop", "length").astype(object)
        reasons[0] = "length"
        batch.non_tensor_batch["finish_reason"] = reasons
        return batch

    def aggregate(summaries, expected_episodes, **kwargs):
        assert sum(summaries) == expected_episodes == count
        return {"episodes": count}

    monkeypatch.setattr(environments, "make_envs", make_envs)
    monkeypatch.setattr(environments, "make_eval_env", lambda config: SimpleNamespace(close=lambda: closed.append("eval")))
    monkeypatch.setattr(rollout_loop, "TrajectoryCollector", lambda *args, **kwargs: SimpleNamespace(multi_turn_loop=collect))
    monkeypatch.setattr(evaluation, "summarize_batch", lambda batch, name: sum(batch.non_tensor_batch["episode_valid"]))
    monkeypatch.setattr(evaluation, "aggregate_summaries", aggregate)
    monkeypatch.setattr(runner, "dump_trajectories", lambda *args, **kwargs: None)
    monkeypatch.setattr(eval_runner, "paper_columns", lambda *args, **kwargs: {})
    results = eval_runner.evaluate_agent(benchmark, SimpleNamespace(tokenizer=None), args, tmp_path, [7])
    assert batches == counts
    assert list(map(len, valid)) == valid_counts
    assert [i for batch in valid for i in batch] == list(range(count))
    assert results[0]["episodes"] == count
    assert results[0]["generated_responses"] == count
    assert results[0]["truncated_responses"] == len(counts)  # Padding must not inflate the count.
    assert results[0]["truncation_rate"] == pytest.approx(len(counts) / count)
    assert closed == (["train", "eval"] if benchmark == "searchqa" else ["eval"])


@pytest.mark.parametrize("benchmarks,options,expected", [
    ("math", [], 24576),
    ("aime24,aime25,hmmt25", [], 24576),
    ("livecodebench_v5,livecodebench_v6", [], 24576),
    ("code", [], 24576),
    ("instruction_following", [], 24576),
    ("alfworld", [], 2560),
    ("searchqa", [], 4608),
    ("all", [], 24576),
    ("math,searchqa", ["--response-length", "128", "--prompt-length", "256"], 4608),
    ("webshop", ["--agent-response-length", "1024"], 5120),
])
def test_engine_capacity_covers_selected_protocols(monkeypatch, benchmarks, options, expected):
    monkeypatch.setattr(eval_runner, "is_tpu", lambda: False)
    calls = []

    def llm(**kwargs):
        calls.append(kwargs)
        return SimpleNamespace(get_tokenizer=lambda: None)

    monkeypatch.setitem(sys.modules, "vllm", SimpleNamespace(LLM=llm))
    args = parser().parse_args(["eval", "--model", "/model", "--benchmarks", benchmarks, *options])
    eval_runner.InferenceBackend("/model", args)
    assert calls[0]["max_model_len"] == expected
    assert calls[0]["max_num_batched_tokens"] <= 12288


def test_agent_finish_reasons_survive_collection_and_trajectory_dump(tmp_path):
    import torch
    from verl import DataProto
    from agent_system.multi_turn_rollout.rollout_loop import TrajectoryCollector, to_list_of_dict
    from opd.training.runner import dump_trajectories

    backend = eval_runner.InferenceBackend.__new__(eval_runner.InferenceBackend)
    backend.response_length = 3
    backend.tokenizer = SimpleNamespace(pad_token_id=0, decode=lambda ids, **kwargs: str(ids))
    backend.generate = lambda ids, **kwargs: [
        SimpleNamespace(token_ids=[1, 2, 3], finish_reason="length"),
        SimpleNamespace(token_ids=[4, 5, 6], finish_reason="stop"),
    ]
    prompts = DataProto.from_dict(tensors={"input_ids": torch.tensor([[7, 8], [9, 10]]),
        "attention_mask": torch.ones((2, 2), dtype=torch.long)},
        non_tensors={"raw_prompt_ids": np.array([[7, 8], [9, 10]], dtype=object)})
    generated = backend.generate_sequences(prompts)
    generated.non_tensor_batch.update(traj_uid=np.array(["a", "b"], dtype=object),
        active_masks=np.array([True, True]), episode_valid=np.array([True, True]))
    rows = to_list_of_dict(generated)
    collector = TrajectoryCollector.__new__(TrajectoryCollector)
    rollout = collector.gather_rollout_data([[rows[0]], [rows[1]]], np.ones(2), np.ones(2),
        {"success_rate": np.ones(2)}, np.array(["a", "b"]), np.zeros(2))
    assert eval_runner.truncation_metrics(rollout.non_tensor_batch["finish_reason"]) == {
        "generated_responses": 2, "truncated_responses": 1, "truncation_rate": .5}
    path = tmp_path / "seed_0.jsonl"
    dump_trajectories(path, rollout, backend.tokenizer)
    records = [json.loads(line) for line in path.read_text().splitlines()]
    assert [row["finish_reason"] for row in records] == ["length", "stop"]
    assert [row["generated_tokens"] for row in records] == [3, 3]
    assert [row["response_token_ids"] for row in records] == [[1, 2, 3], [4, 5, 6]]


def test_multi_turn_progress_counts_generation_rounds_and_resets_per_batch(monkeypatch, capsys):
    monkeypatch.setitem(sys.modules, "vllm", SimpleNamespace(SamplingParams=SimpleNamespace))
    backend = eval_runner.InferenceBackend.__new__(eval_runner.InferenceBackend)
    backend.response_length, backend.temperature, backend.seed = 512, .4, 0

    def generate(prompts, params, use_tqdm):
        with use_tqdm(total=len(prompts)) as bar:
            bar.update(len(prompts))
        return [SimpleNamespace(outputs=[object()]) for _ in prompts]

    backend.llm = SimpleNamespace(generate=generate)
    with eval_runner.batch_progress(backend, "searchqa", 0, 0, 2, 3, 2):
        backend.generate([[1], [2]])
        backend.generate([[3], [4]])
    with eval_runner.batch_progress(backend, "searchqa", 0, 2, 1, 3, 2):
        # Last agent batch has one valid episode and one padding request.
        backend.generate([[5], [5]])
    captured = capsys.readouterr()
    assert "batch=1/2 round=2" in captured.err
    assert "batch=2/2 round=1" in captured.err
    assert "completed=3/3;" in captured.out
    assert "completed=4/3" not in captured.out


def test_interrupted_batch_does_not_report_success(capsys):
    backend = SimpleNamespace()
    with pytest.raises(KeyboardInterrupt):
        with eval_runner.batch_progress(backend, "gsm8k", 0, 2, 2, 5, 2):
            raise KeyboardInterrupt()
    output = capsys.readouterr().out
    assert "interrupted; completed=2/5" in output
    assert "completed=4/5" not in output
