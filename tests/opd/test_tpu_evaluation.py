"""Exercise host-local TPU configuration and distributed result accounting on CPU."""

import json
from pathlib import Path
import sys
from types import SimpleNamespace

import pytest

from opd.benchmarks import devices, eval_runner, merge_eval
from opd.benchmarks.datasets import read_records
from opd.benchmarks.evaluation import summarize_batch
from opd.mopd import parser


def test_tpu_engine_and_global_request_seeds(monkeypatch):
    args = parser().parse_args(["eval", "--model", "/model", "--benchmarks", "gsm8k", "--tp", "2"])
    monkeypatch.setattr(devices, "is_tpu", lambda: True)
    monkeypatch.setattr(eval_runner, "is_tpu", lambda: True)
    monkeypatch.setattr(devices, "patch_tpu_cleanup", lambda: None)
    monkeypatch.setitem(sys.modules, "jax", SimpleNamespace(
        local_devices=lambda backend: [SimpleNamespace(id=i) for i in range(8, 16)]))
    assert devices.configure_eval_parallelism(args)
    assert args.gpus == args.data_parallel_size == 4
    assert eval_runner.search_batch_size(args) == 128
    args.force_ray_backend = True
    calls = {}
    def llm(**kwargs):
        calls.update(kwargs)
        def generate(prompts, params, **kwargs):
            assert [p.seed for p in params] == [None, None]
            return [SimpleNamespace(outputs=[i]) for i in range(len(prompts))]
        return SimpleNamespace(get_tokenizer=lambda: None, generate=generate)
    monkeypatch.setitem(sys.modules, "vllm", SimpleNamespace(LLM=llm, SamplingParams=SimpleNamespace))
    engine = eval_runner.InferenceBackend("/model", args)
    assert calls["additional_config"]["sharding"]["sharding_strategy"]["device_indexes"] == list(range(8, 16))
    assert (calls["tensor_parallel_size"], calls["data_parallel_size"], calls["max_num_seqs"]) == (2, 4, 128)
    assert "gdn_prefill_backend" not in calls and "enforce_eager" not in calls
    assert engine.generate([[1], [2]], request_seeds=[4, 5]) == [0, 1]
    engine.close()
    args.data_parallel_size = 5
    with pytest.raises(ValueError, match="does not fit"):
        devices.tpu_layout(args)


@pytest.mark.parametrize("rank", [0, 1])
def test_explicit_dp_and_teardown_order(tmp_path, monkeypatch, rank):
    events = []
    args = parser().parse_args(["eval", "--model", "/model", "--benchmarks", "alfworld", "--dp", "8",
        "--shard-index", str(rank), "--shard-world", "2", "--project-root", str(tmp_path),
        "--sync-dir", str(tmp_path / "sync"), "--run-name", "test"])
    monkeypatch.setattr(devices, "is_tpu", lambda: True)
    monkeypatch.setattr(devices, "tpu_layout", lambda args: pytest.fail("libtpu probed before job startup"))
    assert devices.configure_eval_parallelism(args) and args.gpus == 8

    def layout(args):
        assert events == ["start"]
        events.append("layout")
        return 1, 8, list(range(8))

    job = SimpleNamespace(start=lambda: events.append("start"), close=lambda: events.append("stop"), env_cache=None)
    backend = SimpleNamespace(close=lambda: events.append("close"))
    monkeypatch.setattr(eval_runner, "EvaluationJob", lambda *args: job)
    monkeypatch.setattr(eval_runner, "configure_paths", lambda root: None)
    monkeypatch.setattr(eval_runner, "is_tpu", lambda: True)
    monkeypatch.setattr(eval_runner, "tpu_layout", layout)
    monkeypatch.setattr(eval_runner, "InferenceBackend", lambda *args: backend)
    monkeypatch.setattr(eval_runner, "evaluate_suite", lambda *args, **kw: events.append("evaluate"))
    monkeypatch.setattr(eval_runner, "sync_tpu_shards", lambda *args, **kw: events.append("sync"))
    eval_runner.run(args, ["alfworld"], "/model")
    assert events == ["start", "layout", "evaluate", "sync", "close", "stop"]


def test_teardown_barrier_requires_each_rank(tmp_path):
    barrier = eval_runner.sync_tpu_shards
    barrier(tmp_path, 1, 2, failed=True)
    with pytest.raises(RuntimeError, match="failed on rank 1"):
        barrier(tmp_path, 0, 2, failed=False)
    fresh = tmp_path / "fresh"
    with pytest.raises(TimeoutError, match=r"waiting for ranks \[1\]"):
        barrier(fresh, 0, 2, failed=False, timeout=0)
    with pytest.raises(RuntimeError, match="failed on rank 0"):
        barrier(fresh, 1, 2, failed=False)
    complete = tmp_path / "complete"
    complete.mkdir()
    (complete / "rank_0.done").touch()
    barrier(complete, 1, 2, failed=False, timeout=0)
    with pytest.raises(FileExistsError):
        barrier(complete, 1, 2, failed=False)


def test_shard_assignment():
    args = SimpleNamespace(shard_world=2, shard_index=1, limit=5)
    for name in ("alfworld", "webshop", "searchqa"):
        seeds, indices, split = eval_runner.agent_shard(name, [8, 4, 9], args)
        assert (seeds, list(indices), split) == ([4], list(range(5)), False)
    for name in ("alfworld", "webshop"):
        assert not eval_runner.has_shard_work(name, [9], args)
    seeds, indices, split = eval_runner.agent_shard("searchqa", [9], args)
    assert (seeds, list(indices), split) == ([9], [1, 3], True)


def test_merge_single_shards(tmp_path, monkeypatch):
    from opd.benchmarks import datasets

    rows = [{"task_id": f"q{i}", "reference_json": "{}", "messages_json": "[]"} for i in range(5)]
    dataset = tmp_path / "data.jsonl"
    dataset.write_text("".join(json.dumps(row) + "\n" for row in rows))
    dataset.with_suffix(".manifest.json").write_text("{}")
    monkeypatch.setattr(datasets, "prepare_dataset", lambda *args: dataset)
    monkeypatch.setattr(merge_eval, "prepare_dataset", lambda *args: dataset)
    monkeypatch.setattr(eval_runner, "configure_paths", lambda path: path)
    monkeypatch.setattr(eval_runner, "is_tpu", lambda: False)
    backend = SimpleNamespace(tokenizer=SimpleNamespace(apply_chat_template=lambda *a, **kw: "",
        encode=lambda *a, **kw: [0]), close=lambda: None)
    backend.generate = lambda ids, request_seeds: [SimpleNamespace(
        text=str(seed), token_ids=[0], finish_reason="length" if seed == 8 else "stop") for seed in request_seeds]
    monkeypatch.setattr(eval_runner, "InferenceBackend", lambda *a: backend)
    shards = []
    for rank in range(2):
        args = parser().parse_args(["eval", "--benchmarks", "aime24", "--model", "/model", "--seeds", "7,13",
            "--run-name", f"rank{rank}", "--project-root", str(tmp_path), "--skip-grading",
            "--shard-world", "2", "--shard-index", str(rank)])
        shards.append(eval_runner.run(args, ["aime24"], Path("/model")))
    def grade(command, **kwargs):
        records = read_records(command[command.index("--samples") + 1])
        seed = records[0]["seed"]
        assert [row["task_id"] for row in records] == [row["task_id"] for row in rows]
        assert [row["response"] for row in records] == [str(seed + i) for i in range(5)]
        Path(command[command.index("--output") + 1]).write_text('{"accuracy":0.8}')
    monkeypatch.setattr(eval_runner.subprocess, "run", grade)
    args = SimpleNamespace(shards=shards[::-1], project_root=tmp_path, output_dir=tmp_path / "merged",
                           skip_existing_grade=False)
    output = merge_eval.merge_eval(args)
    report = merge_eval.read_json(output / "report.json")["aime24"]
    assert report["columns_percent"]["accuracy"] == {"mean": 80, "std": 0}
    assert report["full_coverage"] and report["seeds"] == [7, 13]
    assert [run["truncated_responses"] for run in report["runs"]] == [1, 0]
    args.output_dir = tmp_path / "invalid"
    source = shards[1] / "aime24/seed_7.jsonl"
    data = source.read_text()
    for corrupted, message in ((data + data, "Duplicate"), ("", "Missing")):
        source.write_text(corrupted)
        with pytest.raises(ValueError, match=message):
            merge_eval.merge_eval(args)
        assert not args.output_dir.exists()
    with pytest.raises(ValueError, match="shard"):
        merge_eval.ordered_shards(shards[:1])
    other = merge_eval.read_json(shards[1] / "config.json")
    eval_runner.write_json(shards[1] / "config.json", {**other, "model": "other"})
    with pytest.raises(ValueError, match="model"):
        merge_eval.ordered_shards(shards)


@pytest.mark.parametrize("seed_list", [[7], [9, 7]])
def test_merge_whole_seed_webshop(tmp_path, seed_list):
    configs = []
    for rank in range(2):
        shard = tmp_path / str(rank)
        directory = shard / "webshop"
        directory.mkdir(parents=True)
        config = dict(seeds=seed_list, limit=2, shard_index=rank, shard_world=2,
                      benchmark_decoding={"webshop": {"temperature": .4, "response_length": 512}})
        configs.append((shard, config))
        for seed in seed_list[rank::2]:
            eval_runner.write_json(directory / f"seed_{seed}.json", {"seed": seed, "episodes": 2,
                "task_score": .75, "success_rate": .5, "full_coverage": False})
            with (directory / f"seed_{seed}.jsonl").open("w") as stream:
                for i in range(2):
                    stream.write(json.dumps(dict(data_source="webshop", dataset_index=i, finish_reason="stop")) + "\n")
    target = tmp_path / "merged"
    target.mkdir()
    for seed in seed_list:
        metrics = merge_eval.merge_agent("webshop", seed, configs, target)
        assert metrics["seed"] == seed and metrics["columns"] == {"Score": 75, "Acc.": 50}
        assert metrics["generated_responses"] == 2 and not metrics["full_coverage"]


def test_tpu_agent_job_uses_cpu_ray_and_retriever(monkeypatch):
    from opd.training import services
    args = parser().parse_args(["eval", "--benchmarks", "searchqa", "--model", "/model", "--dp", "8"])
    calls = {}
    class Service:
        def __init__(self, *args, faiss_gpu):
            assert faiss_gpu is False
        def start(self):
            return self
        def close(self):
            calls["service_closed"] = True
    monkeypatch.setattr(services, "RetrieverService", Service)
    monkeypatch.setitem(sys.modules, "ray", SimpleNamespace(is_initialized=lambda: False,
        init=lambda **opts: calls.update(opts), shutdown=lambda: calls.update(shutdown=True)))
    monkeypatch.setattr(eval_runner, "is_tpu", lambda: True)
    monkeypatch.setattr(eval_runner, "ray_job_temp_dir", lambda: "/tmp/ray-test")
    job = eval_runner.EvaluationJob(args, [(args, ["searchqa"])], batch=True)
    job.start()
    job.close()
    assert calls["num_gpus"] == 0 and calls["service_closed"] and calls["shutdown"]


def test_merge_searchqa_checks_global_source_counts(tmp_path):
    counts = merge_eval.SEARCH_EVAL_COUNTS
    sources = [source for source, count in counts.items() for _ in range(count)]
    settings = {"temperature": .4, "response_length": 512}
    destination = tmp_path / "merged"
    destination.mkdir()
    configs = []
    for rank in range(2):
        directory = tmp_path / str(rank) / "searchqa"
        directory.mkdir(parents=True)
        config = dict(limit=None, seeds=[0], shard_index=rank, shard_world=2, benchmark_decoding={"searchqa": settings})
        configs.append((directory.parent, config))
        indices = list(range(rank, len(sources), 2))
        data = dict(traj_uid=indices, dataset_index=indices, episode_rewards=[1] * len(indices),
                    data_source=[sources[i] for i in indices])
        summary = summarize_batch(SimpleNamespace(non_tensor_batch=data), "searchqa")
        eval_runner.write_json(directory / "seed_0.summaries.json", [summary])
        eval_runner.write_json(directory / "seed_0.json", {"seed": 0, "episodes": len(indices)})
        with (directory / "seed_0.jsonl").open("w") as stream:
            for i in indices:
                stream.write(json.dumps(dict(dataset_index=i, data_source=sources[i],
                                             finish_reason="length" if i == 0 else "stop")) + "\n")
    metrics = merge_eval.merge_agent("searchqa", 0, configs, destination)
    assert metrics["full_coverage"] and metrics["unique_task_ids"] == 3125 and metrics["truncated_responses"] == 1
    assert metrics["columns"]["Overall"] == 100
    summary["_task_keys"][0] = "row:nq:0"
    eval_runner.write_json(directory / "seed_0.summaries.json", [summary])
    with pytest.raises(ValueError, match="repeated a task"):
        merge_eval.merge_agent("searchqa", 0, configs, destination)
