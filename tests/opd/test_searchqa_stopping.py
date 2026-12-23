"""Exercise real vLLM stopping and both rollout adapters without loading weights."""

from copy import deepcopy
import json
from pathlib import Path
import string
from types import SimpleNamespace

import numpy as np
from omegaconf import OmegaConf
import pandas as pd
import pytest
import torch
from tokenizers import Tokenizer, decoders, models, pre_tokenizers
from transformers import PreTrainedTokenizerFast
from vllm import SamplingParams
from vllm.v1.engine.detokenizer import IncrementalDetokenizer

from agent_system.environments.env_manager import SearchEnvironmentManager
from agent_system.environments.env_package.search.envs import SearchMultiProcessEnv
from agent_system.environments.env_package.search.projection import search_projection
from agent_system.environments.env_package.search.third_party.skyrl_gym.tools import search as search_tool
from agent_system.multi_turn_rollout.rollout_loop import TrajectoryCollector
from opd.benchmarks.config import build_benchmark_config
from opd.benchmarks.eval_runner import InferenceBackend, decoding_settings
from opd.mopd import parser
from opd.training.runner import dump_trajectories, make_prompt_batch
from verl import DataProto
from verl.workers.rollout.vllm_rollout.vllm_rollout_spmd import vLLMRollout


@pytest.fixture
def tokenizer():
    vocab = {text: i for i, text in enumerate(["[PAD]", "[EOS]", "[UNK]", *string.printable])}
    core = Tokenizer(models.WordLevel(vocab, unk_token="[UNK]"))
    core.pre_tokenizer = pre_tokenizers.Split("", behavior="isolated")
    core.decoder = decoders.Fuse()
    result = PreTrainedTokenizerFast(tokenizer_object=core, pad_token="[PAD]",
                                    eos_token="[EOS]", unk_token="[UNK]")
    result.chat_template = "{{ messages[0]['content'] }}"
    return result


class ScriptedEngine:
    """Feed scripted token streams through the installed vLLM detokenizer."""

    def __init__(self, tokenizer, rounds):
        self.tokenizer, self.rounds, self.calls = tokenizer, iter(rounds), []

    def generate(self, prompts, sampling_params, **kwargs):
        params = sampling_params if isinstance(sampling_params, list) else [sampling_params] * len(prompts)
        self.calls.append((deepcopy(prompts), deepcopy(params)))
        outputs = []
        for prompt, param, text in zip(prompts, params, next(self.rounds), strict=True):
            request = SimpleNamespace(sampling_params=param, request_id="test",
                                      prompt_token_ids=prompt["prompt_token_ids"])
            detok = IncrementalDetokenizer.from_new_request(self.tokenizer, request)
            ids = []
            matched = None
            for token in self.tokenizer.encode(text, add_special_tokens=False)[:param.max_tokens]:
                ids.append(token)
                if param.detokenize:
                    matched = detok.update([token], stop_terminated=False)
                if matched:
                    break
            outputs.append(SimpleNamespace(outputs=[SimpleNamespace(
                token_ids=ids, finish_reason="stop" if matched else "length",
                logprobs=[{token: SimpleNamespace(logprob=-0.25)} for token in ids],
            )]))
        return outputs


def training_backend(tokenizer, engine, monkeypatch):
    from verl.utils.debug import performance

    monkeypatch.setattr(performance, "_get_current_mem_info", lambda: (0, 0, 0, 0))
    backend = vLLMRollout.__new__(vLLMRollout)
    backend.world_size = 1
    backend.pad_token_id = tokenizer.pad_token_id
    backend.config = OmegaConf.create({"response_length": 512, "free_cache_engine": False,
                                      "val_kwargs": {"temperature": .4, "top_p": 1., "top_k": -1}})
    backend.lora_kwargs = {}
    backend.sampling_params = SamplingParams(max_tokens=512, detokenize=False, logprobs=0)
    backend.inference_engine = engine
    return backend


def inference_backend(tokenizer, engine):
    backend = InferenceBackend.__new__(InferenceBackend)
    backend.tokenizer, backend.llm = tokenizer, engine
    backend.response_length, backend.temperature, backend.seed = 512, .4, 0
    backend.progress_label, backend.generation_round = "test", 0
    return backend


@pytest.fixture
def search_env(monkeypatch, tmp_path):
    """Exercise real tool formatting, vector env, history and scoring; stub HTTP only."""
    def retrieve(**kwargs):
        assert kwargs["query"] == "penicillin" and kwargs["topk"] == 3
        return {"result": [[{"document": {"contents": "Alexander Fleming discovered it."}}]]}, None

    monkeypatch.setattr(search_tool, "call_search_api", retrieve)
    config = OmegaConf.create(build_benchmark_config("searchqa", tmp_path, "standard"))
    env = SearchMultiProcessEnv(env_num=1, group_n=1, env_config=config.env)
    try:
        yield env
    finally:
        env.close()


@pytest.mark.parametrize("mode", ["eval", "train", "validation"])
@pytest.mark.parametrize("merged_boundary", [False, True])
def test_searchqa_full_collector_stops_before_hallucinated_tail_and_keeps_masks(
        mode, merged_boundary, tokenizer, monkeypatch, tmp_path, search_env):
    # Qwen can encode the closing '>' and the next opening '<' in one token.
    # Keep that sampled token/log-prob pair, as the teacher's SGLang rollout does.
    if merged_boundary:
        tokenizer.add_tokens(["><"])
    first = "<think>Look it up.</think><search>penicillin</search>"
    second = "<think>Use the evidence.</think><answer>Alexander Fleming</answer>"
    engine = ScriptedEngine(tokenizer, [
        [first + "<information>invented</information><answer>wrong</answer>"],
        [second + "<search>should never run</search>"],
    ])
    backend = (inference_backend(tokenizer, engine) if mode == "eval"
               else training_backend(tokenizer, engine, monkeypatch))
    config = OmegaConf.create(build_benchmark_config("searchqa", tmp_path, "standard", train_batch_size=1))
    config.algorithm = {"filter_groups": {"enable": False}}
    manager = SearchEnvironmentManager(search_env, search_projection, config)
    row = {"data_source": "nq", "env_kwargs": {
        "question": "Who discovered penicillin?", "ground_truth": {"target": ["Alexander Fleming"]},
        "data_source": "nq"}}
    prompt = make_prompt_batch(pd.DataFrame([row]), [0],
                               validate=mode != "train")
    prompt.meta_info["eos_token_id"] = tokenizer.eos_token_id
    if mode == "eval":
        # The evaluation runner attaches the global question seed, independently
        # of batch size. It must survive the real collector into every turn.
        prompt.meta_info["evaluation_request_seeds"] = [903]
    if mode == "validation":
        prompt.meta_info["do_sample"] = True
    collected = TrajectoryCollector(config, tokenizer).multi_turn_loop(
        prompt, backend, manager, is_train=mode == "train")

    actions = [entry["content"] for entry in search_env.envs[0].chat_history if entry["role"] == "assistant"]
    assert actions == ["<search>penicillin</search>", "<answer>Alexander Fleming</answer>"]
    assert collected.non_tensor_batch["is_action_valid"].tolist() == [True, True]
    assert collected.non_tensor_batch["episode_success"].tolist() == [1., 1.]
    assert "stop" not in prompt.meta_info  # Domain settings never mutate the caller.
    second_prompt = tokenizer.decode(engine.calls[1][0][0]["prompt_token_ids"])
    # Frozen from GRPO-public a0f5b93c0be6485559993dde3cb41733e273ad44:
    # GRPO/agent_system/searchqa/{prompts,environment}.py. Do not derive the
    # expectation from our template: that would miss protocol/whitespace drift.
    fixture = Path(__file__).parent / "fixtures/searchqa_grpo_second_prompt.json"
    expected_prompt = json.loads(fixture.read_text())["prompt"]
    assert second_prompt == expected_prompt
    assert engine.calls[1][0][0]["prompt_token_ids"] == tokenizer.encode(expected_prompt, add_special_tokens=False)
    assert "invented" not in second_prompt and "wrong" not in second_prompt
    for _, params in engine.calls:
        if mode == "eval":
            assert [p.seed for p in params] == [903]
        assert all(p.stop == ["</search>", "</answer>"] and p.include_stop_str_in_output
                   and p.detokenize for p in params)
        assert all(p.temperature == (1.0 if mode == "train" else .4) for p in params)
    retained = [text + ("<" if merged_boundary else "") for text in (first, second)]
    for i, text in enumerate(retained):
        ids = tokenizer.encode(text, add_special_tokens=False)
        mask = collected.batch["attention_mask"][i, -512:].bool()
        assert mask.sum() == len(ids)
        assert collected.batch["responses"][i, mask].tolist() == ids
        assert (collected.batch["responses"][i, len(ids):] == tokenizer.pad_token_id).all()
        assert collected.batch["input_ids"][i, -512:].tolist() == collected.batch["responses"][i].tolist()
        if mode != "eval":
            assert (collected.batch["rollout_log_probs"][i, mask] == -.25).all()
    output = tmp_path / "trajectory.jsonl"
    dump_trajectories(output, collected, tokenizer)
    assert [json.loads(line)["response"] for line in output.read_text().splitlines()] == retained
    if mode != "eval":
        assert backend.sampling_params.stop == [] and not backend.sampling_params.detokenize


@pytest.mark.parametrize("pad_is_eos", [False, True])
@pytest.mark.parametrize("greedy", [False, True])
def test_training_masks_no_eos_mixed_lengths_and_stop_does_not_leak(
        tokenizer, monkeypatch, pad_is_eos, greedy):
    if pad_is_eos:
        tokenizer.pad_token = tokenizer.eos_token
    texts = ["<search>q</search>ignored", "unfinished", "x" * 512, "done[EOS]"]
    engine = ScriptedEngine(tokenizer, [texts, ["<answer>ok</answer>keep going"]])
    backend = training_backend(tokenizer, engine, monkeypatch)

    def prompts(n, stop):
        return DataProto.from_dict(tensors={
            "input_ids": torch.ones(n, 2, dtype=torch.long),
            "attention_mask": torch.ones(n, 2, dtype=torch.long),
            "position_ids": torch.arange(2).expand(n, -1)},
            non_tensors={"raw_prompt_ids": np.array([[3, 4]] * n, dtype=object)},
            meta_info={"eos_token_id": tokenizer.eos_token_id, "do_sample": not greedy,
                       **({"stop": ["</search>", "</answer>"]} if stop else {})})

    result = backend.generate_sequences(prompts(4, True))
    assert result.batch["attention_mask"][:, -512:].sum(dim=-1).tolist() == [18, 10, 512, 5]
    other = backend.generate_sequences(prompts(1, False))
    assert engine.calls[-1][1][0].stop == []
    assert tokenizer.decode(other.batch["responses"][0], skip_special_tokens=True) == "<answer>ok</answer>keep going"


def test_sampling_options_restore_after_generation_failure(tokenizer, monkeypatch):
    backend = training_backend(tokenizer, None, monkeypatch)
    with pytest.raises(RuntimeError, match="generation failed"):
        with backend.update_sampling_params(stop=["</search>"], detokenize=True,
                                            include_stop_str_in_output=True):
            raise RuntimeError("generation failed")
    assert backend.sampling_params.stop == []
    assert not backend.sampling_params.detokenize
    assert not backend.sampling_params.include_stop_str_in_output


def test_mopd_validation_request_seeds_and_stopping_reach_real_vllm_adapter(tokenizer, monkeypatch):
    engine = ScriptedEngine(tokenizer, [["<answer>a</answer>ignore", "<answer>b</answer>ignore"]])
    backend = training_backend(tokenizer, engine, monkeypatch)
    batch = DataProto.from_dict(tensors={"input_ids": torch.tensor([[3], [4]]),
        "attention_mask": torch.ones((2, 1), dtype=torch.long), "position_ids": torch.zeros((2, 1), dtype=torch.long)},
        non_tensors={"raw_prompt_ids": np.array([[3], [4]], dtype=object), "validation_seed": np.array([7, 19])},
        meta_info={"validate": True, "do_sample": True, "eos_token_id": tokenizer.eos_token_id,
                   "stop": ["</search>", "</answer>"]})
    result = backend.generate_sequences(batch)
    params = engine.calls[0][1]
    assert [p.seed for p in params] == [7, 19]
    assert all(p.temperature == .4 and p.include_stop_str_in_output for p in params)
    assert result.non_tensor_batch["finish_reason"].tolist() == ["stop", "stop"]
    assert tokenizer.batch_decode(result.batch["responses"], skip_special_tokens=True) == [
        "<answer>a</answer>", "<answer>b</answer>"]
    assert backend.sampling_params.seed is None and backend.sampling_params.temperature == 1.
    assert not backend.sampling_params.stop


def test_only_searchqa_enables_action_stops_and_records_them(tmp_path):
    args = parser().parse_args(["eval", "--model", "/model", "--project-root", str(tmp_path)])
    for benchmark in ("searchqa", "alfworld", "webshop"):
        stops = ["</search>", "</answer>"] if benchmark == "searchqa" else []
        config = build_benchmark_config(benchmark, tmp_path)
        assert config["env"]["rollout"]["stop"] == stops
        settings = decoding_settings(benchmark, args)
        assert settings["stop"] == stops
        assert settings["include_stop_str_in_output"] == bool(stops)
    assert "stop" not in decoding_settings("gsm8k", args)
