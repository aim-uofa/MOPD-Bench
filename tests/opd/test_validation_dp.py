"""Validation scheduling/state isolation and question DP, without GPU weights."""

from contextlib import nullcontext
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from omegaconf import OmegaConf
import pytest
import torch

from opd.benchmarks import eval_runner
from opd.benchmarks.inference_dp import QuestionParallelPool
from opd.mopd import parser
from opd.training import validation
from opd.training.mopd_runner import make_config
from opd.training.schedule import DomainRoute
from verl import DataProto


def train_args(root, *options):
    return parser().parse_args(["train", "--project-root", str(root), "--student", "/student",
        "--domains", "math", "--teacher", "math=/teacher", "--run-name", "test", *options])


@pytest.mark.parametrize("options,interval,steps", [
    ([], None, []), (["--val-every"], 10, [10, 20, 23]),
    (["--val-every", "7"], 7, [7, 14, 21, 23]),
    (["--validate-every", "23"], 23, [23]),
])
def test_opt_in_schedule_config_and_engine_capacity(tmp_path, options, interval, steps):
    args = train_args(tmp_path, "--prompt-length", "1024", "--response-length", "512", *options)
    routes = [DomainRoute("math", "/teacher")]
    config = make_config(args, routes)
    assert args.val_every == interval
    assert [s for s in range(1, 24) if validation.should_validate(s, 23, interval)] == steps
    assert config.mopd.validation.enabled == bool(interval)
    assert config.trainer.test_freq == (interval or -1)
    assert config.actor_rollout_ref.rollout.max_model_len == (24576 if interval else 1536)
    assert config.actor_rollout_ref.rollout.response_length == 512
    assert config.actor_rollout_ref.rollout.temperature == 1.
    val_args = validation.validation_args(args, routes)
    if interval:
        assert val_args.temperature == .4
        assert validation.validation_seeds(val_args.benchmarks) == {
            "gsm8k": [0], "math500": [0], "aime24": list(range(8)),
            "aime25": list(range(8)), "hmmt25": list(range(8))}
    else:
        assert val_args is None


@pytest.mark.parametrize("value", ["0", "-2", "1.2"])
def test_invalid_validation_interval(tmp_path, value):
    with pytest.raises(SystemExit):
        train_args(tmp_path, "--val-every", value)


@pytest.mark.parametrize("gpus", [1, 2, 8])
def test_validation_search_batch_scales_without_changing_training_batch(tmp_path, gpus):
    args = train_args(tmp_path, "--gpus", str(gpus), "--batch-size", "3", "--val-every",
                      "--val-benchmarks", "searchqa,aime24,aime25,hmmt25")
    val = validation.validation_args(args, [])
    assert val.batch_size == 32 * gpus
    assert args.batch_size == 3
    assert validation.validation_seeds(val.benchmarks) == {
        "searchqa": [0], **{b: list(range(8)) for b in ("aime24", "aime25", "hmmt25")}}


@pytest.mark.parametrize("benchmarks,capacity", [
    ("aime24,aime25,hmmt25", 24576),
    ("livecodebench_v5,livecodebench_v6", 24576), ("code", 24576),
    ("math,instruction_following", 24576),
])
def test_validation_reserves_capacity_for_per_benchmark_limits(tmp_path, benchmarks, capacity):
    # A small explicit training budget must not override held-out validation.
    args = train_args(tmp_path, "--prompt-length", "1024", "--response-length", "512",
                      "--val-every", "--val-benchmarks", benchmarks)
    config = make_config(args, [DomainRoute("math", "/teacher")])
    assert config.actor_rollout_ref.rollout.response_length == 512
    assert config.actor_rollout_ref.rollout.max_model_len == capacity
    settings = config.mopd.validation.benchmark_decoding
    for setting in settings.values():
        assert setting.response_length == 16384


class RemoteCall:
    def __init__(self, function):
        self.remote = function


@pytest.mark.parametrize("count,gpus", [(1, 8), (3, 8), (35, 8), (32, 2)])
def test_question_dp_preserves_order_seeds_and_stop_even_when_replicas_finish_out_of_order(monkeypatch, count, gpus):
    import ray

    pool = QuestionParallelPool.__new__(QuestionParallelPool)
    submitted, values = [], {}

    def generate(rank, prompts, seeds, response, temperature, stop, label):
        assert response == 512 and temperature == .4 and stop == ["</search>"]
        submitted.extend((p[0], seed, rank) for p, seed in zip(prompts, seeds))
        ref = len(values)
        values[ref] = [SimpleNamespace(text=str(p[0]), token_ids=p, finish_reason="stop") for p in prompts]
        return ref

    pool.actors = [SimpleNamespace(generate=RemoteCall(lambda *args, rank=rank: generate(rank, *args)))
                   for rank in range(gpus)]
    monkeypatch.setattr(ray, "wait", lambda refs, **kwargs: ([refs[-1]], refs[:-1]))
    monkeypatch.setattr(ray, "get", lambda ref: values[ref])
    results = pool.generate([[i] for i in range(count)], list(range(17, 17 + count)), 512, .4, ["</search>"], "test")
    assert [o.text for o in results] == list(map(str, range(count)))
    assert sorted(submitted) == [(i, 17 + i, i % gpus) for i in range(count)]
    assert len(values) == min(count, gpus)


def test_question_dp_cleanup_kills_all_replicas_after_failure(monkeypatch):
    import ray

    pool = QuestionParallelPool.__new__(QuestionParallelPool)
    actors = pool.actors = [SimpleNamespace(close=RemoteCall(lambda: object())) for _ in range(3)]
    killed = []
    monkeypatch.setattr(ray, "get", lambda *a, **kw: (_ for _ in ()).throw(RuntimeError("worker died")))
    monkeypatch.setattr(ray, "kill", lambda actor, **kw: killed.append(actor))
    with pytest.raises(RuntimeError, match="worker died"):
        pool.close()
    assert killed == actors and not pool.actors


@pytest.mark.parametrize("count,gpus", [(3, 8), (131, 4), (240, 8), (271, 8)])
@pytest.mark.parametrize("explicit_seeds", [False, True])
def test_training_validation_adapter_pads_unpads_and_keeps_global_request_seeds(count, gpus, explicit_seeds):
    calls = []

    def generate(batch):
        calls.append(batch)
        assert len(batch) % gpus == 0
        assert batch.meta_info["validate"] and batch.meta_info["do_sample"]
        assert batch.meta_info["stop"] == ["</answer>"]
        assert batch.meta_info["validation_settings"]["response_length"] == 512
        return DataProto.from_dict(non_tensors={"response_token_ids": batch.non_tensor_batch["raw_prompt_ids"],
            "finish_reason": np.full(len(batch), "stop", dtype=object)})

    workers = SimpleNamespace(world_size=gpus, generate_validation=generate)
    tokenizer = SimpleNamespace(pad_token_id=0, decode=lambda ids, **kw: str(ids))
    backend = validation.TrainingValidationBackend(workers, tokenizer,
        SimpleNamespace(prompt_length=100, response_length=512, temperature=.4))
    backend.seed = 19
    seeds = [(2**32 - 2 + i % 30) % 2**32 for i in range(count)] if explicit_seeds else None
    results = backend.generate([[i + 1] for i in range(count)], stop=["</answer>"], request_seeds=seeds)
    assert [r.token_ids for r in results] == [[i + 1] for i in range(count)]
    all_seeds = [int(seed) for batch in calls for seed in batch.non_tensor_batch["validation_seed"]]
    assert all_seeds[:count] == (seeds if explicit_seeds else list(range(19, 19 + count)))
    assert len(calls) == (count + 32 * gpus - 1) // (32 * gpus)


@pytest.mark.parametrize("fail", [False, True])
@pytest.mark.parametrize("shared_config", [False, True])
@pytest.mark.parametrize("validation_length", [16384, 32768])
def test_live_worker_restores_training_config_and_rng_on_success_or_error(monkeypatch, fail, shared_config, validation_length):
    from opd.training import worker as module
    from verl.workers.fsdp_workers import ActorRolloutRefWorker

    worker = module.OPDWorker.__new__(module.OPDWorker)
    worker.config = OmegaConf.create({"rollout": {"response_length": 4096, "prompt_length": 98304,
                                                 "val_kwargs": {"temperature": .7}}})
    rollout_config = worker.config.rollout if shared_config else OmegaConf.create({
        "response_length": 512, "prompt_length": 4096, "val_kwargs": {"temperature": .2}})
    worker.rollout = SimpleNamespace(config=rollout_config, sampling_params=SimpleNamespace(max_tokens=4096))
    worker.rollout_sharding_manager = SimpleNamespace(gen_random_states=torch.tensor([123]))
    before = [OmegaConf.to_container(c) for c in (worker.config.rollout, rollout_config)]
    monkeypatch.setattr(module, "get_torch_device", lambda: SimpleNamespace(current_device=lambda: 0))
    monkeypatch.setattr(torch.random, "fork_rng", lambda **kw: nullcontext())

    def rollout(self, prompts):
        assert self.config.rollout.response_length == self.rollout.config.response_length == validation_length
        assert self.rollout.sampling_params.max_tokens == validation_length
        assert self.rollout.config.val_kwargs.temperature == .4
        self.rollout_sharding_manager.gen_random_states = torch.tensor([999])
        if fail:
            raise RuntimeError("generation failure")
        return DataProto.from_dict(tensors={"responses": torch.tensor([[5, 6, 0], [7, 0, 0]])},
            non_tensors={"generated_tokens": np.array([2, 1]), "finish_reason": np.array(["stop", "length"], dtype=object)})

    monkeypatch.setattr(ActorRolloutRefWorker, "generate_sequences", rollout)
    prompts = DataProto(meta_info={"validation_settings": {"response_length": validation_length,
                                                           "prompt_length": 8192, "temperature": .4}})
    if fail:
        with pytest.raises(RuntimeError, match="generation failure"):
            worker.generate_validation(prompts)
    else:
        result = worker.generate_validation(prompts)
        assert result.batch is None
        assert result.non_tensor_batch["response_token_ids"].tolist() == [[5, 6], [7]]
        assert result.non_tensor_batch["finish_reason"].tolist() == ["stop", "length"]
    assert [OmegaConf.to_container(c) for c in (worker.config.rollout, rollout_config)] == before
    assert worker.rollout.sampling_params.max_tokens == 4096
    assert worker.rollout_sharding_manager.gen_random_states.tolist() == [123]


@pytest.mark.parametrize("fail", [False, True])
def test_validation_artifacts_and_rng_isolation(tmp_path, monkeypatch, fail):
    import random

    args = validation.validation_args(train_args(tmp_path, "--val-every", "--val-benchmarks", "gsm8k,aime24"), [])
    seeds_seen = []

    def evaluate(benchmark, backend, args, directory, seeds):
        seeds_seen.append((benchmark, seeds))
        random.random()
        np.random.random()
        torch.rand(1)
        if fail:
            raise RuntimeError("grading failure")
        return [{"seed": s, "columns": {"accuracy": float(s)}, "full_coverage": True} for s in seeds]

    monkeypatch.setattr(eval_runner, "evaluate_single", evaluate)
    rng = random.getstate(), np.random.get_state(), torch.get_rng_state().clone()
    if fail:
        with pytest.raises(RuntimeError, match="grading failure"):
            validation.run_validation(SimpleNamespace(world_size=2), None, args, 10, tmp_path)
    else:
        metrics = validation.run_validation(SimpleNamespace(world_size=2), None, args, 10, tmp_path)
        assert metrics["phase"] == "validation" and metrics["step"] == 10
        assert seeds_seen == [("gsm8k", [0]), ("aime24", list(range(8)))]
        report = json.loads((tmp_path / "validation/global_step_10/report.json").read_text())
        config = json.loads((tmp_path / "validation/global_step_10/config.json").read_text())
        assert config["benchmark_seed_batching"] == {"gsm8k": "sequential", "aime24": "pooled"}
        assert report["gsm8k"]["columns_percent"]["accuracy"]["std"] is None
        assert report["aime24"]["columns_percent"]["accuracy"]["mean"] == 3.5
        assert report["aime24"]["columns_percent"]["accuracy"]["std"] == pytest.approx(np.std(range(8), ddof=1))
    status = json.loads((tmp_path / "validation/global_step_10/status.json").read_text())
    assert status["status"] == ("failed" if fail else "completed")
    assert random.getstate() == rng[0]
    assert np.random.get_state()[1].tolist() == rng[1][1].tolist()
    assert torch.equal(torch.get_rng_state(), rng[2])


@pytest.mark.parametrize("enabled", [False, True])
def test_training_loop_validates_updated_student_and_resumes_next_update(tmp_path, monkeypatch, enabled):
    import pandas as pd
    import ray
    from verl.single_controller import ray as ray_controller
    from verl import utils
    from opd import models
    from opd.benchmarks import datasets
    from opd.training import mopd_runner, runner, single_turn

    events = []
    args = train_args(tmp_path, "--steps", "3", "--batch-size", "1", "--gpus", "2", "--no-save",
                      "--domains", "math,code", "--teacher", "code=/code_teacher",
                      *(["--val-every", "2", "--val-benchmarks", "gsm8k,aime24,code"] if enabled else []))
    selected_lengths, validation_lengths = [], []
    data = tmp_path / "train.parquet"
    pd.DataFrame({"data_source": ["math"]}).to_parquet(data)
    monkeypatch.setattr(datasets, "prepare_dataset", lambda *a, **kw: data)
    monkeypatch.setattr(models, "audit_models", lambda *a: {})
    monkeypatch.setattr(mopd_runner, "configure_paths", lambda root: Path(root))
    monkeypatch.setattr(ray, "is_initialized", lambda: False)
    monkeypatch.setattr(ray, "init", lambda **kw: None)
    monkeypatch.setattr(ray, "shutdown", lambda: events.append("shutdown"))
    monkeypatch.setattr(ray, "remote", lambda cls: cls)
    monkeypatch.setattr(ray_controller, "RayResourcePool", lambda **kw: None)
    monkeypatch.setattr(ray_controller, "RayClassWithInitArgs", lambda *a, **kw: None)
    monkeypatch.setattr(runner, "dump_trajectories", lambda *a, **kw: None)
    tokenizer = SimpleNamespace(pad_token_id=0, decode=lambda ids, **kw: str(ids[0]))
    monkeypatch.setattr(utils, "hf_tokenizer", lambda *a: tokenizer)

    class Workers:
        world_size = 2
        updates = 0

        def init_model(self):
            events.append("init")

        def select_domain(self, teacher, response_length, prompt_length, seed):
            events.append("select")
            assert response_length == (16384 if teacher == "/code_teacher" else 4096)
            selected_lengths.append(response_length)

        def score_batch(self, batch):
            events.append("score")
            return DataProto.from_dict(tensors={"score": torch.zeros((len(batch), 1))})

        def update_opd(self, batch):
            self.updates += 1
            events.append(f"update{self.updates}")
            return DataProto(meta_info={"metrics": {"optimizer_updates": self.updates}})

        def generate_validation(self, batch):
            events.append(f"validate{self.updates}")
            validation_lengths.append(batch.meta_info["validation_settings"]["response_length"])
            tokens = np.empty(len(batch), dtype=object)
            tokens[:] = [[self.updates] for _ in range(len(batch))]
            return DataProto.from_dict(non_tensors={"response_token_ids": tokens,
                "finish_reason": np.full(len(batch), "stop", dtype=object)})

    workers = Workers()
    monkeypatch.setattr(ray_controller, "RayWorkerGroup", lambda **kw: workers)

    def collect(*a):
        events.append("rollout")
        config = a[-1]
        assert config.data.max_response_length == config.actor_rollout_ref.rollout.response_length == selected_lengths[-1]
        return DataProto.from_dict(tensors={"responses": torch.tensor([[2, 3]]),
                                            "response_mask": torch.ones((1, 2))})

    monkeypatch.setattr(single_turn, "collect_single_turn", collect)

    def evaluate(benchmark, backend, args, directory, seeds):
        backend.response_length = eval_runner.decoding_settings(benchmark, args)["response_length"]
        result = []
        for seed in seeds:
            backend.seed = seed
            output = backend.generate([[1]])[0]
            result.append({"seed": seed, "columns": {"accuracy": float(output.text)}, "full_coverage": True})
        return result

    monkeypatch.setattr(eval_runner, "evaluate_single", evaluate)
    output = mopd_runner.run(args, [DomainRoute("math", "/teacher"), DomainRoute("code", "/code_teacher")])
    assert workers.updates == 3 and events[-1] == "shutdown"
    assert selected_lengths == [4096, 16384, 4096]
    assert json.loads((output / "identity.json").read_text())["domain_response_lengths"] == {"math": 4096, "code": 16384}
    assert events.count("score") == events.count("rollout") == events.count("select") == 3
    metrics = [json.loads(line) for line in (output / "metrics.jsonl").read_text().splitlines()]
    assert [m["step"] for m in metrics if m["phase"] == "train"] == [1, 2, 3]
    assert all(m["time/step"] >= 0 for m in metrics if m["phase"] == "train")
    assert [m["step"] for m in metrics if m["phase"] == "validation"] == ([2, 3] if enabled else [])
    assert (output / "validation").exists() == enabled
    if enabled:
        assert events.count("validate2") == events.count("validate3") == 13
        assert validation_lengths == [16384] * 26
        assert events.index("update2") < events.index("validate2") < events.index("update3") < events.index("validate3")
        for step in (2, 3):
            report = json.loads((output / f"validation/global_step_{step}/report.json").read_text())
            assert report["aime24"]["columns_percent"]["accuracy"]["mean"] == step
    assert json.loads((output / "status.json").read_text())["status"] == "completed"
