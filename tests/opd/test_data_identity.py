"""Real goal identities survive collection; generated paths track final config."""

import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from omegaconf import OmegaConf
import pandas as pd
import pytest
import torch

from agent_system.environments.env_package.webshop.envs import WebshopWorker
from agent_system.multi_turn_rollout.rollout_loop import TrajectoryCollector
from opd.benchmarks.evaluation import aggregate_summaries, summarize_batch
from opd.cli import parser
from opd.config import build_config
from opd.training.runner import dump_trajectories, make_prompt_batch
from verl import DataProto


class TinyTokenizer:
    pad_token_id = 0

    def apply_chat_template(self, *args, **kwargs):
        return "observation"

    def encode(self, *args, **kwargs):
        return [1, 2]

    def __call__(self, *args, **kwargs):
        return {"input_ids": torch.tensor([[1, 2]]), "attention_mask": torch.ones(1, 2, dtype=torch.long)}

    def batch_decode(self, tokens, **kwargs):
        return ["search[soap]"] * len(tokens)

    def decode(self, tokens, **kwargs):
        return "search[soap]"


class ScriptedRollout:
    world_size = 1

    def generate_sequences(self, prompts):
        responses = torch.ones(len(prompts), 1, dtype=torch.long)
        ids = torch.cat((prompts.batch["input_ids"], responses), dim=1)
        mask = torch.cat((prompts.batch["attention_mask"], torch.ones_like(responses)), dim=1)
        return DataProto.from_dict(tensors={
            "responses": responses, "input_ids": ids, "attention_mask": mask,
            "position_ids": torch.arange(ids.shape[1]).expand_as(ids),
        })


class ScriptedWebshop:
    """Exercise the real worker's goal-ID construction without Ray or a JVM."""

    def __init__(self, goals):
        self.goals = goals

    def reset(self, kwargs):
        self.turn = 0
        worker = WebshopWorker.__new__(WebshopWorker)
        worker.env = SimpleNamespace(reset=lambda session: ("buy soap", {}),
                                     get_available_actions=lambda: {})
        infos = [worker.reset(goal)[1] for goal in self.goals]
        return {"text": ["buy soap"] * len(self.goals), "image": None}, infos

    def step(self, actions):
        self.turn += 1
        size = len(self.goals)
        # Identity must survive even when step metadata does not repeat it.
        return ({"text": ["results"] * size, "image": None}, np.zeros(size),
                np.full(size, self.turn == 2), [{} for _ in range(size)])

    def success_evaluator(self, **kwargs):
        return {"success_rate": np.zeros(len(self.goals)),
                "webshop_task_score (not success_rate)": np.zeros(len(self.goals))}


@pytest.mark.parametrize("goals,duplicate", [([7, 7], True), ([7, 8], False)])
def test_webshop_goal_identity_survives_full_collector_and_dump(tmp_path, goals, duplicate):
    config = OmegaConf.create({
        "data": {"max_prompt_length": 4, "truncation": "left", "return_raw_chat": True},
        "env": {"max_steps": 2, "rollout": {"n": 1}},
        "algorithm": {"filter_groups": {"enable": False}},
    })
    frame = pd.DataFrame([{"data_source": "webshop"}, {"data_source": "webshop"}])
    tokenizer = TinyTokenizer()
    collected = TrajectoryCollector(config, tokenizer).multi_turn_loop(
        make_prompt_batch(frame, [0, 1], validate=True), ScriptedRollout(),
        ScriptedWebshop(goals), is_train=False,
    )
    assert collected.non_tensor_batch["task_id"].tolist() == [
        f"webshop:goal:{goal}" for goal in goals for _ in range(2)
    ]
    destination = tmp_path / "trajectories.jsonl"
    dump_trajectories(destination, collected, tokenizer)
    rows = [json.loads(line) for line in destination.read_text().splitlines()]
    assert [row["task_id"] for row in rows] == collected.non_tensor_batch["task_id"].tolist()
    summary = summarize_batch(collected, "webshop")
    if duplicate:
        with pytest.raises(ValueError, match="repeated a task: task:webshop:goal:7"):
            aggregate_summaries([summary], expected_episodes=2)
    else:
        result = aggregate_summaries([summary], expected_episodes=2)
        assert result["unique_task_ids"] == 2


@pytest.mark.parametrize("benchmark,profile,train_name,val_name", [
    ("alfworld", "standard", "train_3.parquet", "test_2.parquet"),
    ("webshop", "standard", "train_3.parquet", "test_2.parquet"),
    ("searchqa", "smoke", "train_seed0_n3.parquet", "test_seed0_n2.parquet"),
    ("searchqa", "standard", "train.parquet", "searchqa.parquet"),
])
def test_generated_data_paths_follow_final_batch_overrides(tmp_path, benchmark, profile, train_name, val_name):
    args = parser().parse_args(["--student", "/models/student", "--teacher", "/models/teacher",
        "train", "--project-root", str(tmp_path), "--benchmark", benchmark, "--profile", profile,
        "--set", "data.train_batch_size=3", "--set", "data.val_batch_size=2",
        "--set", "env.rollout.n=2",
    ])
    config = build_config(args)
    assert Path(config.data.train_files).name == train_name
    assert Path(config.data.val_files).name == val_name
    assert config.env.rollout.n == 2


def test_explicit_custom_files_survive_batch_override(tmp_path):
    train = tmp_path / "custom_train.parquet"
    val = tmp_path / "custom_test.parquet"
    args = parser().parse_args(["--student", "/models/student", "--teacher", "/models/teacher",
        "train", "--project-root", str(tmp_path), "--benchmark", "webshop",
        "--set", "data.train_batch_size=3", "--set", "data.val_batch_size=2",
        "--set", f"data.train_files={train}", "--set", f"data.val_files={val}",
    ])
    config = build_config(args)
    assert config.data.train_files == str(train)
    assert config.data.val_files == str(val)


def test_final_fixed_environment_size_is_validated(tmp_path):
    args = parser().parse_args(["--student", "/models/student", "--teacher", "/models/teacher",
        "eval", "--project-root", str(tmp_path), "--benchmark", "alfworld",
        "--set", "data.val_batch_size=141",
    ])
    with pytest.raises(ValueError, match="cannot exceed 140"):
        build_config(args)
