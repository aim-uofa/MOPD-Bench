"""CPU-only scorer and worker checks; these are not GPU/FSDP integration tests."""

from types import SimpleNamespace

import pytest
import torch

from opd.methods import DistillationBatch, get_method
from opd.scoring import extract_features, response_logits, validate_tokenizers


class PositionLogitsModel:
    def __init__(self, truncate=True, too_short=False):
        self.truncate = truncate
        self.too_short = too_short
        self.seen = None

    def __call__(self, **kwargs):
        self.seen = kwargs
        length = kwargs["input_ids"].shape[1]
        logits = torch.arange(length, dtype=torch.float32).reshape(1, length, 1).expand(1, length, 5)
        if self.truncate:
            keep = kwargs["logits_to_keep"] - int(self.too_short)
            logits = logits[:, -keep:]
        return SimpleNamespace(logits=logits)


def causal_batch():
    # Left-padded prompt, followed by two generated tokens and one response pad.
    return {
        "input_ids": torch.tensor([[0, 0, 11, 12, 21, 22, 0]]),
        "attention_mask": torch.tensor([[0, 0, 1, 1, 1, 1, 0]]),
        "position_ids": torch.tensor([[0, 0, 0, 1, 2, 3, 0]]),
        "responses": torch.tensor([[21, 22, 0]]),
    }


@pytest.mark.parametrize("truncate", [False, True])
def test_response_logits_causal_shift_preserves_exact_padded_inputs(truncate):
    batch = causal_batch()
    model = PositionLogitsModel(truncate)
    output = response_logits(model, batch, temperature=2)
    torch.testing.assert_close(output[0, :, 0], torch.tensor([1.5, 2.0, 2.5]))
    assert output.shape == (1, 3, 5)
    assert model.seen["input_ids"] is batch["input_ids"]
    assert model.seen["attention_mask"] is batch["attention_mask"]
    assert model.seen["position_ids"] is batch["position_ids"]
    assert model.seen["logits_to_keep"] == 4
    assert model.seen["use_cache"] is False


def test_response_logits_rejects_insufficient_causal_logits_and_multirow_input():
    with pytest.raises(RuntimeError, match="insufficient"):
        response_logits(PositionLogitsModel(too_short=True), causal_batch())
    batch = {key: value.repeat(2, 1) for key, value in causal_batch().items()}
    with pytest.raises(ValueError, match="microbatch size 1"):
        response_logits(PositionLogitsModel(), batch)


@pytest.mark.parametrize("temperature", [0, -1, float("nan"), float("inf")])
def test_temperature_must_be_positive_and_finite(temperature):
    with pytest.raises(ValueError):
        response_logits(PositionLogitsModel(), causal_batch(), temperature)


@pytest.mark.parametrize("chunk_size", [1, 2, 7, 64])
def test_shared_extractor_matches_full_softmax_entropy_and_both_supports(chunk_size):
    logits = (torch.arange(42).reshape(2, 3, 7).float().sin() * 2).requires_grad_()
    labels = torch.tensor([[0, 1, 2], [3, 4, 5]])
    queries = torch.tensor([[[0, 2], [1, 3], [2, 4]], [[3, 5], [4, 6], [5, 0]]])
    actual = extract_features(logits, labels, top_k=3, query_ids=queries,
                              entropy=True, full=True, chunk_size=chunk_size)
    logp = logits.log_softmax(-1)
    top_values, top_ids = logp.topk(3, dim=-1)
    torch.testing.assert_close(actual["sampled_log_probs"], logp.gather(-1, labels[..., None]).squeeze(-1))
    torch.testing.assert_close(actual["topk_log_probs"], top_values)
    torch.testing.assert_close(actual["topk_ids"], top_ids)
    torch.testing.assert_close(actual["queried_log_probs"], logp.gather(-1, queries))
    torch.testing.assert_close(actual["full_log_probs"], logp)
    torch.testing.assert_close(actual["entropy"], -(logp.exp() * logp).sum(-1))
    assert torch.all(actual["topk_log_probs"].exp().sum(-1) < 1)
    # All outputs share a correct differentiable logits graph, without in-place corruption.
    actual_loss = sum(actual[key].sum() for key in ("sampled_log_probs", "queried_log_probs", "entropy"))
    expected_loss = (logp.gather(-1, labels[..., None]).sum() + logp.gather(-1, queries).sum()
                     - (logp.exp() * logp).sum())
    actual_gradient = torch.autograd.grad(actual_loss, logits, retain_graph=True)[0]
    expected_gradient = torch.autograd.grad(expected_loss, logits)[0]
    torch.testing.assert_close(actual_gradient, expected_gradient)


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_extractor_promotes_reductions_and_handles_large_finite_logits(dtype):
    logits = torch.tensor([[[10000, 9992, -10000]]], dtype=dtype)
    out = extract_features(logits, torch.tensor([[1]]), top_k=2, entropy=True, full=True)
    assert out["sampled_log_probs"].dtype == torch.float32
    assert all(torch.isfinite(value).all() for value in out.values())
    torch.testing.assert_close(out["full_log_probs"].exp().sum(-1), torch.ones((1, 1)))


def test_query_support_cannot_silently_transpose_token_states():
    # Same element count is not sufficient: every query belongs to one token state.
    with pytest.raises(ValueError, match="[Qq]uer"):
        extract_features(torch.randn(2, 3, 7), torch.zeros(2, 3, dtype=torch.long),
                         query_ids=torch.zeros(3, 2, 2, dtype=torch.long))


@pytest.mark.parametrize("kwargs", [{"top_k": 0}, {"top_k": 8}, {"chunk_size": 0}])
def test_extractor_rejects_invalid_support_and_chunk_sizes(kwargs):
    with pytest.raises(ValueError):
        extract_features(torch.zeros(2, 3, 7), torch.zeros(2, 3, dtype=torch.long), **kwargs)


class TokenizerStub:
    bos_token_id = 1
    eos_token_id = 2
    pad_token_id = 0
    all_special_ids = [0, 1, 2]

    def __init__(self, vocab=None):
        self.vocab = vocab or {"pad": 0, "bos": 1, "eos": 2, "a": 3, "b": 4}

    def get_vocab(self):
        return self.vocab


def test_tokenizer_validation_checks_mapping_and_special_ids_not_only_size():
    original = TokenizerStub()
    identical = TokenizerStub(dict(reversed(list(original.get_vocab().items()))))
    assert validate_tokenizers(original, identical) == validate_tokenizers(original, original)
    swapped = TokenizerStub({"pad": 0, "bos": 1, "eos": 2, "a": 4, "b": 3})
    with pytest.raises(ValueError, match="mappings differ"):
        validate_tokenizers(original, swapped)
    wrong_eos = TokenizerStub()
    wrong_eos.eos_token_id = 1
    with pytest.raises(ValueError, match="eos_token_id"):
        validate_tokenizers(original, wrong_eos)


@pytest.mark.parametrize("name", ["vanilla_opd_sampled_token", "exopd", "vopd", "eopd", "aopd", "vanilla_opd_teacher_topk", "vanilla_opd_student_topk"])
def test_scorer_to_method_same_teacher_smoke_has_expected_gradient(name):
    logits = torch.tensor([[[1.4, 0.6, -0.2, -0.8]]], requires_grad=True)
    labels = torch.tensor([[0]])
    teacher = extract_features(logits.detach(), labels, top_k=2, entropy=True, full=True)
    current = extract_features(logits, labels, query_ids=teacher["topk_ids"], full=True)
    batch = DistillationBatch(
        current["sampled_log_probs"], teacher["sampled_log_probs"], teacher["sampled_log_probs"],
        torch.ones((1, 1), dtype=torch.bool),
        student_on_teacher_topk=current["queried_log_probs"], teacher_topk_log_probs=teacher["topk_log_probs"],
        old_student_topk_log_probs=teacher["topk_log_probs"], student_on_student_topk=current["queried_log_probs"],
        teacher_on_student_topk=teacher["topk_log_probs"], teacher_entropy=teacher["entropy"],
        reference_log_probs=teacher["sampled_log_probs"], student_full_log_probs=current["full_log_probs"],
        teacher_full_log_probs=teacher["full_log_probs"],
    )
    get_method(name, {"tau": 0}).loss(batch).token_loss.sum().backward()
    if name in {"eopd", "aopd"}:
        assert logits.grad.abs().sum() > 1e-5
        assert logits.grad[..., 2:].min() > 0
    else:
        torch.testing.assert_close(logits.grad, torch.zeros_like(logits.grad), atol=2e-7, rtol=0)


class TinyActor(torch.nn.Module):
    def __init__(self, logits):
        super().__init__()
        self.logits = torch.nn.Parameter(torch.tensor(logits, dtype=torch.float32))

    def clip_grad_norm_(self, limit):
        # CPU harness exercises normalization, without imposing a mock clipping artifact.
        return self.logits.grad.norm()


class RecordingSGD(torch.optim.SGD):
    def step(self, closure=None):
        self.saved_gradient = self.param_groups[0]["params"][0].grad.clone()
        self.steps = getattr(self, "steps", 0) + 1
        return super().step(closure)


def worker_harness(monkeypatch, method="vanilla_opd_sampled_token", method_config=None, same_teacher=False):
    # Importing the worker does not instantiate models or initialize Ray/FSDP.
    import opd.training.worker as module

    worker = object.__new__(module.OPDWorker)
    worker._world_size = 1
    worker.method = get_method(method, method_config)
    worker.opd_config = {"token_chunk_size": 2, "top_k": 2}
    worker.config = SimpleNamespace(actor=SimpleNamespace(grad_clip=100.0))
    worker.actor_module_fsdp = TinyActor([0.3, -0.2, 0.7])
    worker.teacher = TinyActor([0.3, -0.2, 0.7] if same_teacher else [0.8, 0.1, -0.6])
    worker.teacher.requires_grad_(False)
    worker.reference = None
    worker.actor_optimizer = RecordingSGD(worker.actor_module_fsdp.parameters(), lr=0.1)
    worker.actor_lr_scheduler = torch.optim.lr_scheduler.LambdaLR(worker.actor_optimizer, lambda _: 1.0)
    worker.events = []
    worker._load_actor = lambda optimizer=False: worker.events.append(("load", optimizer))
    worker._offload_actor = lambda optimizer=False: worker.events.append(("offload", optimizer))

    def forward(model, batch):
        worker.events.append(("forward", "actor" if model is worker.actor_module_fsdp else "teacher", torch.is_grad_enabled()))
        return model.logits.reshape(1, 1, -1).expand(*batch["responses"].shape, -1)

    worker._forward = forward
    monkeypatch.setattr(module, "get_torch_device", lambda: SimpleNamespace(current_device=lambda: "cpu"))
    monkeypatch.setattr(torch.cuda, "synchronize", lambda: None)
    monkeypatch.setattr(torch.cuda, "max_memory_allocated", lambda: 0)
    return worker, module


def worker_data(worker, labels, mask):
    from verl import DataProto

    labels = torch.tensor(labels, dtype=torch.long)
    mask = torch.tensor(mask, dtype=torch.long)
    old = worker.actor_module_fsdp.logits.detach().log_softmax(-1)[labels]
    teacher = worker.teacher.logits.detach().log_softmax(-1)[labels]
    return DataProto.from_dict(tensors={
        "input_ids": torch.cat([torch.ones((len(labels), 1), dtype=torch.long), labels], dim=1),
        "responses": labels,
        "attention_mask": torch.ones((len(labels), labels.shape[-1] + 1), dtype=torch.long),
        "position_ids": torch.arange(labels.shape[-1] + 1).expand(len(labels), -1),
        "response_mask": mask, "old_log_probs": old, "teacher_log_probs": teacher,
    })


def test_worker_token_normalization_matches_global_mean_with_unequal_ranks_and_padding(monkeypatch):
    # Simulate two FSDP ranks' local accumulation; then apply FSDP's gradient average.
    label_shards = [[[0, 1, 2], [1, 0, 2]], [[2, 0, 1], [0, 0, 0]]]
    mask_shards = [[[1, 1, 1], [1, 0, 0]], [[1, 1, 0], [0, 0, 0]]]
    global_count = 6
    gradients = []
    all_labels, all_masks = [], []
    for labels, mask in zip(label_shards, mask_shards):
        worker, module = worker_harness(monkeypatch)
        data = worker_data(worker, labels, mask)
        calls = []

        def all_reduce(value):
            if not calls:
                value.fill_(global_count)
            calls.append(value)

        monkeypatch.setattr(module.dist, "all_reduce", all_reduce)
        monkeypatch.setattr(module.dist, "get_world_size", lambda: 2)
        result = worker.update_opd(data)
        gradients.append(worker.actor_optimizer.saved_gradient)
        assert worker.actor_optimizer.steps == 1
        assert result.meta_info["metrics"]["optimizer_updates"] == 1
        assert worker.events[0] == ("load", True)
        assert worker.events[-1] == ("offload", True)
        assert len([event for event in worker.events if event[0] == "forward"]) == 2
        all_labels += labels
        all_masks += mask
    logits = torch.tensor([0.3, -0.2, 0.7], requires_grad=True)
    labels = torch.tensor(all_labels)
    mask = torch.tensor(all_masks, dtype=torch.bool)
    logp = logits.log_softmax(-1)[labels]
    teacher = torch.tensor([0.8, 0.1, -0.6]).log_softmax(-1)[labels]
    expected_batch = DistillationBatch(logp, logp.detach(), teacher, mask)
    expected = get_method("vanilla_opd_sampled_token").loss(expected_batch).token_loss.sum() / global_count
    expected.backward()
    torch.testing.assert_close(torch.stack(gradients).mean(0), logits.grad, atol=1e-7, rtol=1e-5)


def test_worker_full_vopd_scores_detached_scalar_without_rpc_full_vocab(monkeypatch):
    worker, _ = worker_harness(monkeypatch, "vopd", {"baseline": "full"})
    data = worker_data(worker, [[0, 1, 2]], [[1, 1, 0]])
    output = worker.score_batch(data)
    assert "detached_baseline" in output.batch
    assert not any("full_log_probs" in key for key in output.batch.keys())
    p = worker.actor_module_fsdp.logits.detach().log_softmax(-1)
    q = worker.teacher.logits.detach().log_softmax(-1)
    expected = -(p.exp() * (p - q)).sum()
    torch.testing.assert_close(output.batch["detached_baseline"], expected.expand(1, 3))
    assert not output.batch["detached_baseline"].requires_grad
    forwards = [event for event in worker.events if event[0] == "forward"]
    assert forwards == [("forward", "actor", False), ("forward", "teacher", False)]
    assert worker.events[-1] == ("offload", False)


def test_full_distribution_plugin_still_executes_score_batch(monkeypatch):
    worker, module = worker_harness(monkeypatch)
    worker.method = combination_method({"student_full_log_probs", "teacher_full_log_probs"})
    monkeypatch.setattr(module.dist, "all_reduce", lambda value: None)
    monkeypatch.setattr(module.dist, "get_world_size", lambda: 1)
    data = worker_data(worker, [[0, 1, 2]], [[1, 1, 0]])
    del data.batch["old_log_probs"]
    del data.batch["teacher_log_probs"]
    scores = worker.score_batch(data)
    score_forwards = [event for event in worker.events if event[0] == "forward"]
    assert score_forwards == [("forward", "actor", False), ("forward", "teacher", False)]
    assert {"old_log_probs", "teacher_log_probs"} <= set(scores.batch.keys())
    assert not any("full_log_probs" in key for key in scores.batch.keys())
    output = worker.update_opd(data.union(scores))
    assert output.meta_info["metrics"]["optimizer_updates"] == 1


def test_score_reshards_fsdp1_root_before_manual_offload(monkeypatch):
    worker, module = worker_harness(monkeypatch)
    worker._world_size = 2
    worker.actor_module_fsdp._handle = SimpleNamespace(reshard=lambda enabled: worker.events.append(("reshard", enabled)))
    monkeypatch.setattr(module, "fsdp_version", lambda model: 1)
    worker.score_batch(worker_data(worker, [[0, 1, 2]], [[1, 1, 1]]))
    assert worker.events[-2:] == [("reshard", True), ("offload", False)]


def test_worker_releases_loaded_actor_when_zero_token_batch_is_rejected(monkeypatch):
    worker, module = worker_harness(monkeypatch)
    monkeypatch.setattr(module.dist, "all_reduce", lambda value: None)
    monkeypatch.setattr(module.dist, "get_world_size", lambda: 1)
    data = worker_data(worker, [[0, 1, 2]], [[0, 0, 0]])
    with pytest.raises(ValueError, match="without generated tokens"):
        worker.update_opd(data)
    assert worker.events[-1] == ("offload", True)


@pytest.mark.parametrize("benchmark,do_sample,temperature", [("alfworld", True, 0.4), ("webshop", True, 0.4), ("searchqa", False, 0.0)])
def test_benchmark_validation_sampling_matches_declared_recipe(benchmark, do_sample, temperature):
    from opd.cli import parser
    from opd.config import build_config

    config = build_config(parser().parse_args(["--student", "/models/student", "--teacher", "/models/teacher", "train", "--benchmark", benchmark]))
    assert config.actor_rollout_ref.rollout.val_kwargs.do_sample is do_sample
    assert config.actor_rollout_ref.rollout.val_kwargs.temperature == temperature


def test_aligned_recipe_rejects_truncated_training_topk_override():
    from opd.cli import parser
    from opd.config import build_config

    args = parser().parse_args(["--student", "/models/student", "--teacher", "/models/teacher", "train", "--set", "actor_rollout_ref.rollout.top_k=2"])
    with pytest.raises(ValueError, match="[Tt]op.?[Kk]|full.support"):
        build_config(args)


def test_all_methods_keep_shared_optimization_and_rollout_settings_identical():
    from opd.cli import parser
    from opd.config import build_config
    from omegaconf import OmegaConf

    paths = ["actor_rollout_ref.actor.optim", "actor_rollout_ref.actor.ppo_epochs",
             "actor_rollout_ref.actor.grad_clip", "actor_rollout_ref.rollout",
             "data", "env", "trainer.total_training_steps"]
    names = ["vanilla_opd_sampled_token", "exopd", "eopd", "vopd", "aopd", "vanilla_opd_teacher_topk", "vanilla_opd_student_topk"]
    configs = [build_config(parser().parse_args(["--student", "/models/student", "--teacher", "/models/teacher", "train", "--method", name])) for name in names]
    for path in paths:
        expected = OmegaConf.select(configs[0], path)
        for config in configs[1:]:
            assert OmegaConf.select(config, path) == expected, path


@pytest.mark.parametrize("teacher_ids,student_ids", [
    ([0, 1], [3, 4]), ([0, 1, 2], [2, 4]), ([3, 0], None), (None, [2, 1]), (None, None),
])
def test_student_support_extractor_keeps_distinct_supports_and_gradients(monkeypatch, teacher_ids, student_ids):
    import opd.scoring.distributions as module

    logits = torch.tensor([[[1.1, 0.3, -0.2, 0.8, -0.7]]], requires_grad=True)
    labels = torch.tensor([[1]])
    teacher = None if teacher_ids is None else torch.tensor([[teacher_ids]])
    student = None if student_ids is None else torch.tensor([[student_ids]])
    original = module.extract_features
    calls = []

    def tracked(*args, **kwargs):
        calls.append(kwargs.get("query_ids"))
        return original(*args, **kwargs)

    monkeypatch.setattr(module, "extract_features", tracked)
    actual = module.extract_student_features(logits, labels, teacher_topk_ids=teacher, student_topk_ids=student)
    assert len(calls) == 1
    dense = logits.log_softmax(-1)
    expected = {"student_log_probs": dense.gather(-1, labels.unsqueeze(-1)).squeeze(-1)}
    if teacher is not None:
        expected["student_on_teacher_topk"] = dense.gather(-1, teacher)
    if student is not None:
        expected["student_on_student_topk"] = dense.gather(-1, student)
    assert set(actual) == set(expected)
    for key in expected:
        torch.testing.assert_close(actual[key], expected[key])
    actual_loss = sum((i + 1) * actual[key].square().sum() for i, key in enumerate(expected))
    expected_loss = sum((i + 1) * expected[key].square().sum() for i, key in enumerate(expected))
    torch.testing.assert_close(torch.autograd.grad(actual_loss, logits, retain_graph=True)[0],
                               torch.autograd.grad(expected_loss, logits)[0])


def test_student_support_extractor_rejects_mismatched_state_dimensions():
    from opd.scoring import extract_student_features

    with pytest.raises(ValueError, match="query dimensions"):
        extract_student_features(torch.zeros(2, 3, 5), torch.zeros(2, 3, dtype=torch.long),
                                 teacher_topk_ids=torch.zeros(3, 2, 2, dtype=torch.long))


def combination_method(requirements):
    from opd.methods import DistillationMethod

    class CombinationMethod(DistillationMethod):
        name = "test_feature_combination"
        required_features = frozenset(requirements)

        def _loss(self, batch):
            value = 0.4 * batch.student_log_probs
            if "student_on_teacher_topk" in self.requirements:
                value = value - 2 * batch.student_on_teacher_topk.sum(-1)
            if "student_on_student_topk" in self.requirements:
                value = value - 0.3 * batch.student_on_student_topk.sum(-1)
            if "student_full_log_probs" in self.requirements:
                value = value + 0.15 * batch.student_full_log_probs.square().mean(-1)
            if "teacher_full_log_probs" in self.requirements:
                value = value + 0.2 * batch.teacher_full_log_probs.square().mean(-1)
            metrics = {"plugin/sample_logp": (batch.student_log_probs * batch.mask).sum() / batch.mask.sum().clamp_min(1)}
            return value, metrics

    return CombinationMethod()


@pytest.mark.parametrize("full", ["compact", "student", "teacher", "both"])
@pytest.mark.parametrize("support", ["teacher", "student", "both"])
def test_worker_composable_full_and_topk_features_match_dense_gradient(monkeypatch, full, support):
    worker, module = worker_harness(monkeypatch)
    requirements = set()
    if support in {"teacher", "both"}:
        requirements.add("student_on_teacher_topk")
    if support in {"student", "both"}:
        requirements.add("student_on_student_topk")
    if full in {"student", "both"}:
        requirements.add("student_full_log_probs")
    if full in {"teacher", "both"}:
        requirements.add("teacher_full_log_probs")
    worker.method = combination_method(requirements)
    monkeypatch.setattr(module.dist, "all_reduce", lambda value: None)
    monkeypatch.setattr(module.dist, "get_world_size", lambda: 1)
    labels = [[0, 1, 2], [2, 0, 1]]
    mask = torch.tensor([[1, 1, 0], [1, 0, 0]], dtype=torch.bool)
    data = worker_data(worker, labels, mask.tolist())
    scores = worker.score_batch(data)
    assert not any("full_log_probs" in key for key in scores.batch.keys())
    worker.events.clear()
    logits = worker.actor_module_fsdp.logits.detach().clone().requires_grad_()
    p = logits.log_softmax(-1)
    q = worker.teacher.logits.detach().log_softmax(-1)
    expected = 0.4 * p[torch.tensor(labels)]
    if "student_on_teacher_topk" in requirements:
        expected = expected - 2 * p[q.topk(2).indices].sum()
    if "student_on_student_topk" in requirements:
        expected = expected - 0.3 * p[p.detach().topk(2).indices].sum()
    if "student_full_log_probs" in requirements:
        expected = expected + 0.15 * p.square().mean()
    if "teacher_full_log_probs" in requirements:
        expected = expected + 0.2 * q.square().mean()
    expected_loss = expected[mask].mean()
    expected_loss.backward()
    output = worker.update_opd(data.union(scores))
    torch.testing.assert_close(worker.actor_optimizer.saved_gradient, logits.grad, atol=2e-6, rtol=2e-6)
    assert output.meta_info["metrics"]["loss"] == pytest.approx(expected_loss.item(), abs=2e-6)
    assert output.meta_info["metrics"]["plugin/sample_logp"] == pytest.approx(p.detach()[torch.tensor(labels)][mask].mean().item(), abs=1e-6)
    assert worker.teacher.logits.grad is None
    actor_forwards = [event for event in worker.events if event[:2] == ("forward", "actor")]
    teacher_forwards = [event for event in worker.events if event[:2] == ("forward", "teacher")]
    assert len(actor_forwards) == 2
    assert len(teacher_forwards) == (2 if "teacher_full_log_probs" in requirements else 0)


def test_full_plugin_can_request_all_existing_scored_features(monkeypatch):
    worker, module = worker_harness(monkeypatch)
    worker.method = combination_method({
        "student_on_teacher_topk", "student_on_student_topk", "student_full_log_probs",
        "teacher_full_log_probs", "teacher_topk_ids", "student_topk_ids", "teacher_topk_log_probs",
        "teacher_on_student_topk", "old_student_topk_log_probs", "teacher_entropy", "reference_log_probs",
        "detached_baseline",
    })
    worker.reference = worker.teacher
    monkeypatch.setattr(module.dist, "all_reduce", lambda value: None)
    monkeypatch.setattr(module.dist, "get_world_size", lambda: 1)
    data = worker_data(worker, [[0, 1, 2]], [[1, 1, 0]])
    scores = worker.score_batch(data)
    assert not any("full_log_probs" in key for key in scores.batch.keys())
    assert worker.update_opd(data.union(scores)).meta_info["metrics"]["optimizer_updates"] == 1


@pytest.mark.parametrize("feature", ["old_student_full_log_probs", "unimplemented_feature"])
def test_worker_explicitly_rejects_unsupported_feature_before_loading_actor(monkeypatch, feature):
    worker, _ = worker_harness(monkeypatch)
    worker.method = combination_method({feature})
    data = worker_data(worker, [[0]], [[1]])
    with pytest.raises(ValueError, match="not streamed|Unsupported"):
        worker.score_batch(data)
    assert not worker.events
