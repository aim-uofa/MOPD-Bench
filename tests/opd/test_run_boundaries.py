"""Reject empty training and retain correct status when resource cleanup fails."""

import json
from pathlib import Path
from types import SimpleNamespace

import pandas as pd
import pytest
import torch

from opd.cli import parser
from opd.config import build_config
from opd.training import runner
from verl import DataProto


@pytest.mark.parametrize("command", ["train", "smoke"])
@pytest.mark.parametrize("value", ["0", "-1", "true", "1.5"])
def test_training_rejects_nonpositive_or_noninteger_final_steps(tmp_path, command, value):
    args = parser().parse_args(["--student", "/models/student", "--teacher", "/models/teacher",
        command, "--project-root", str(tmp_path),
        "--set", f"trainer.total_training_steps={value}",
    ])
    with pytest.raises(ValueError, match="total_training_steps must be a positive integer"):
        build_config(args)


def test_evaluation_does_not_require_positive_training_steps(tmp_path):
    args = parser().parse_args(["--student", "/models/student", "--teacher", "/models/teacher", "eval", "--project-root", str(tmp_path), "--steps", "0"])
    assert build_config(args).trainer.total_training_steps == 0


@pytest.mark.parametrize("override", [
    "trainer.n_gpus_per_node=0", "trainer.save_freq=0", "trainer.test_freq=0",
    "data.max_response_length=0", "env.max_steps=0",
    "actor_rollout_ref.actor.optim.lr=0", "actor_rollout_ref.actor.optim.lr=.nan",
    "actor_rollout_ref.actor.optim.lr=.inf", "actor_rollout_ref.rollout.gpu_memory_utilization=1.1",
])
def test_runtime_rejects_invalid_final_dimensions_and_rates(tmp_path, override):
    args = parser().parse_args(["--student", "/models/student", "--teacher", "/models/teacher", "train", "--project-root", str(tmp_path), "--set", override])
    with pytest.raises(ValueError):
        build_config(args)


def _mock_run(monkeypatch, tmp_path, *, primary_error=None, cleanup_fails=False, existing_ray=False):
    """Exercise the real runner's control flow with every GPU/service call stubbed."""
    import agent_system.environments
    import agent_system.multi_turn_rollout.rollout_loop
    import opd.benchmarks
    import opd.benchmarks.evaluation
    import opd.training.services
    import verl.utils

    # The real runtime validates the bundled JVM before entering the runner.
    jvm = tmp_path / "conda-envs/mopd_eval/lib/server/libjvm.so"
    jvm.parent.mkdir(parents=True)
    jvm.touch()
    args = parser().parse_args(["--student", "/models/student", "--teacher", "/models/teacher",
        "train" if primary_error else "eval", "--project-root", str(tmp_path),
        "--benchmark", "searchqa", "--profile", "smoke", "--run-name", "boundary",
        "--no-save", "--no-eval",
    ])
    config = build_config(args)
    default_files = {key: str(config.data[key]) for key in ("train_files", "val_files")}
    events = []

    def close(name):
        events.append(name)
        if cleanup_fails:
            raise OSError(f"cannot close {name}")

    envs = SimpleNamespace(close=lambda: close("train_environment"))
    val_envs = SimpleNamespace(close=lambda: close("validation_environment"))

    class Retriever:
        def __init__(self, *args, **kwargs):
            pass

        def start(self):
            events.append("retriever_start")
            return self

        def close(self):
            close("retriever")

    def collect(*args, **kwargs):
        if primary_error:
            raise primary_error
        return object()

    def prepare(*args, **kwargs):
        # Keep the original default paths even if a test selects a custom file.
        # This mirrors prepare_benchmark_data's independent default preparation.
        for filename in default_files.values():
            path = Path(filename)
            path.parent.mkdir(parents=True, exist_ok=True)
            pd.DataFrame([{"data_source": "nq"}]).to_parquet(path)
        return {"data": default_files}

    monkeypatch.setattr(opd.benchmarks, "validate_benchmark_assets", lambda *a, **kw: {})
    monkeypatch.setattr(opd.benchmarks, "prepare_benchmark_data", prepare)
    monkeypatch.setattr(opd.training.services, "RetrieverService", Retriever)
    monkeypatch.setattr(runner.ray, "is_initialized", lambda: existing_ray)
    monkeypatch.setattr(runner.ray, "init", lambda **kw: events.append("ray_init"))
    monkeypatch.setattr(runner.ray, "remote", lambda cls: cls)
    monkeypatch.setattr(runner.ray, "shutdown", lambda: close("ray"))
    monkeypatch.setattr(runner, "RayResourcePool", lambda **kw: object())
    monkeypatch.setattr(runner, "RayClassWithInitArgs", lambda *a, **kw: object())
    monkeypatch.setattr(runner, "RayWorkerGroup", lambda **kw: SimpleNamespace(init_model=lambda: None))
    monkeypatch.setattr(verl.utils, "hf_tokenizer", lambda path: object())
    monkeypatch.setattr(agent_system.environments, "make_envs", lambda config: (envs, val_envs))
    monkeypatch.setattr(agent_system.multi_turn_rollout.rollout_loop, "TrajectoryCollector",
                        lambda *a, **kw: SimpleNamespace(multi_turn_loop=collect))
    monkeypatch.setattr(runner.pd, "read_parquet", lambda path: pd.DataFrame([{"data_source": "nq"}]))
    monkeypatch.setattr(opd.benchmarks.evaluation, "summarize_batch", lambda *a, **kw: {})
    monkeypatch.setattr(opd.benchmarks.evaluation, "aggregate_summaries", lambda *a, **kw: {"episodes": 1})
    monkeypatch.setattr(runner, "dump_trajectories", lambda *a, **kw: None)
    return config, events, tmp_path / "results/boundary/status.json"


def test_success_is_recorded_after_all_owned_resources_close(monkeypatch, tmp_path):
    config, events, status_path = _mock_run(monkeypatch, tmp_path)
    defaults = {key: str(config.data[key]) for key in ("train_files", "val_files")}
    assert runner.run(config) == status_path.parent
    assert {key: str(config.data[key]) for key in defaults} == defaults
    assert all(Path(path).is_file() for path in defaults.values())
    status = json.loads(status_path.read_text())
    assert status["status"] == "completed"
    assert status["cleanup_errors"] == []
    assert events[-4:] == ["train_environment", "validation_environment", "ray", "retriever"]


@pytest.mark.parametrize("key", ["train_files", "val_files"])
def test_missing_custom_dataset_fails_before_ray_or_environments(monkeypatch, tmp_path, key):
    import agent_system.environments

    config, events, status_path = _mock_run(monkeypatch, tmp_path)
    missing = tmp_path / f"missing_custom_{key}.parquet"
    config.data[key] = str(missing)
    monkeypatch.setattr(runner.ray, "init", lambda **kw: pytest.fail("Ray must not start for missing data"))
    monkeypatch.setattr(agent_system.environments, "make_envs",
                        lambda config: pytest.fail("Environments must not start for missing data"))
    with pytest.raises(FileNotFoundError, match=f"Configured data.{key} is missing"):
        runner.run(config)
    assert config.data[key] == str(missing)
    assert not missing.exists()
    assert events == []  # No retriever was started either.
    assert not status_path.exists()


def test_cleanup_failures_attempt_every_resource_and_mark_failed(monkeypatch, tmp_path):
    config, events, status_path = _mock_run(monkeypatch, tmp_path, cleanup_fails=True)
    with pytest.raises(RuntimeError, match="Owned resource cleanup failed"):
        runner.run(config)
    status = json.loads(status_path.read_text())
    assert status["status"] == "failed"
    assert [item["resource"] for item in status["cleanup_errors"]] == [
        "train_environment", "validation_environment", "ray", "retriever",
    ]
    assert events[-4:] == ["train_environment", "validation_environment", "ray", "retriever"]


def test_training_exception_stays_primary_when_cleanup_also_fails(monkeypatch, tmp_path):
    original = ValueError("original rollout failure")
    config, events, status_path = _mock_run(monkeypatch, tmp_path, primary_error=original, cleanup_fails=True)
    with pytest.raises(ValueError) as raised:
        runner.run(config)
    assert raised.value is original
    status = json.loads(status_path.read_text())
    assert status["status"] == "failed"
    assert status["error"] == "ValueError: original rollout failure"
    assert len(status["cleanup_errors"]) == 4
    assert events[-1] == "retriever"


def test_existing_ray_session_is_not_shut_down(monkeypatch, tmp_path):
    config, events, status_path = _mock_run(monkeypatch, tmp_path, existing_ray=True)
    with pytest.raises(RuntimeError, match="own Ray session"):
        runner.run(config)
    status = json.loads(status_path.read_text())
    assert status["status"] == "failed"
    assert events == ["retriever_start", "retriever"]


@pytest.mark.parametrize("save_fails", [False, True])
def test_checkpoint_pruning_waits_for_complete_metadata(monkeypatch, tmp_path, save_fails):
    import agent_system.multi_turn_rollout.rollout_loop
    import opd.training.checkpoints

    config, events, status_path = _mock_run(monkeypatch, tmp_path)
    config.opd_run.command = "train"
    config.opd_run.save = True
    events.clear()

    class Workers:
        world_size = 1

        def init_model(self):
            pass

        def score_batch(self, batch):
            return DataProto.from_dict(
                tensors={"old_log_probs": torch.zeros_like(batch.batch["responses"], dtype=torch.float32)},
                meta_info={"scoring_metrics": {}},
            )

        def update_opd(self, batch):
            return DataProto(meta_info={"metrics": {"loss": 0.1, "grad_norm": 0.2}})

        def save_checkpoint(self, local_path, hdfs_path, step, *, max_ckpt_to_keep):
            assert max_ckpt_to_keep is None
            events.append("save")
            if save_fails:
                raise RuntimeError("checkpoint save failed")
            Path(local_path).mkdir(parents=True)

    def collect(*args, **kwargs):
        return DataProto.from_dict(tensors={
            "responses": torch.ones(1, 1, dtype=torch.long),
            "attention_mask": torch.ones(1, 2, dtype=torch.long),
            "input_ids": torch.ones(1, 2, dtype=torch.long),
        })

    def prune(checkpoint_root, keep):
        events.append("prune")
        destination = Path(checkpoint_root) / "global_step_1"
        assert json.loads((destination / "runner.json").read_text())["step"] == 1
        assert (destination / "run_config.yaml").is_file()
        return [str(Path(checkpoint_root) / "global_step_0")]

    monkeypatch.setattr(runner, "RayWorkerGroup", lambda **kw: Workers())
    monkeypatch.setattr(agent_system.multi_turn_rollout.rollout_loop, "TrajectoryCollector",
                        lambda *a, **kw: SimpleNamespace(multi_turn_loop=collect))
    monkeypatch.setattr(runner, "episode_metrics", lambda *a, **kw: {})
    monkeypatch.setattr(opd.training.checkpoints, "prune_completed_checkpoints", prune)
    if save_fails:
        with pytest.raises(RuntimeError, match="checkpoint save failed"):
            runner.run(config)
        assert "save" in events and "prune" not in events
    else:
        runner.run(config)
        assert events.index("prune") > events.index("save")
        checkpoint = json.loads((status_path.parent / "checkpoint.json").read_text())
        assert len(checkpoint["pruned"]) == 1
    # An update occurred even when its subsequent checkpoint write failed.
    status = json.loads(status_path.read_text())
    assert status["step"] == 1
    assert status["status"] == ("failed" if save_fails else "completed")
