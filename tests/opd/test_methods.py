"""Small exact distributions verify objective values and actual gradients on CPU."""

from dataclasses import fields, replace

import pytest
import torch

from opd.methods import (
    DistillationBatch, DistillationMethod, MethodConfig, get_method, list_methods,
    load_method_plugin,
)


DTYPE = torch.float64


def tensor(value, *, grad=False):
    return torch.tensor(value, dtype=DTYPE, requires_grad=grad)


def complete_batch(shape=(2, 3), k=2):
    """Independent token states, with genuinely different student/teacher supports."""
    student_logits = tensor([0.2, 1.0, -0.7, 0.6]).expand(*shape, 4).clone().requires_grad_()
    teacher_logits = tensor([1.0, -0.5, 0.8, 0.1]).expand(*shape, 4).clone()
    student = student_logits.log_softmax(-1)
    teacher = teacher_logits.log_softmax(-1)
    old = student.detach().clone()
    teacher_ids = teacher.topk(k, dim=-1).indices
    student_ids = old.topk(k, dim=-1).indices
    batch = DistillationBatch(
        student_log_probs=student[..., 0], old_log_probs=old[..., 0],
        teacher_log_probs=teacher[..., 0], mask=torch.ones(shape, dtype=torch.bool),
        student_on_teacher_topk=student.gather(-1, teacher_ids),
        teacher_topk_log_probs=teacher.gather(-1, teacher_ids), teacher_topk_ids=teacher_ids,
        old_student_topk_log_probs=old.gather(-1, student_ids),
        student_on_student_topk=student.gather(-1, student_ids),
        teacher_on_student_topk=teacher.gather(-1, student_ids), student_topk_ids=student_ids,
        teacher_entropy=-(teacher.exp() * teacher).sum(-1),
        reference_log_probs=old[..., 0] - 0.4,
        student_full_log_probs=student, teacher_full_log_probs=teacher,
        old_student_full_log_probs=old,
    )
    return batch, student_logits


ALL_METHODS = (
    "vanilla_opd_sampled_token", "exopd", "eopd", "vopd", "aopd",
    "vanilla_opd_teacher_topk", "vanilla_opd_student_topk",
)


def test_registry_discovers_all_baselines_and_method_defaults():
    assert set(ALL_METHODS) <= set(list_methods())
    assert "vanilla_opd_full_vocab" not in list_methods()
    assert get_method("exopd").config.get("lambda") == 1.2
    assert get_method("aopd").config.get("beta") == 1.0
    assert "old_student_topk_log_probs" in get_method("vopd").requirements
    assert get_method("vopd", {"baseline": "full"}).requirements == {"detached_baseline"}
    assert get_method("vanilla_opd_sampled_token", MethodConfig(clip_epsilon=None)).config.clip_epsilon is None
    for removed in ("not_a_method", "vanilla_opd_full_vocab", "full_vocab"):
        with pytest.raises(ValueError, match="Unknown method"):
            get_method(removed)


@pytest.mark.parametrize("name", ALL_METHODS)
@pytest.mark.parametrize("shape", [(), (4,), (2, 3), (2, 1, 3)])
def test_arbitrary_token_shapes_have_unreduced_finite_loss_and_gradients(name, shape):
    batch, logits = complete_batch(shape)
    output = get_method(name).loss(batch)
    assert output.token_loss.shape == shape
    assert torch.isfinite(output.token_loss).all()
    output.token_loss.sum().backward()
    assert torch.isfinite(logits.grad).all()
    assert all(not value.requires_grad for value in output.metrics.values() if isinstance(value, torch.Tensor))


def test_enumerated_sampled_policy_gradient_equals_exact_conditional_reverse_kl():
    logits = tensor([0.5, -0.2, 0.9], grad=True)
    student = logits.log_softmax(-1)
    teacher = tensor([0.2, 0.55, 0.25]).log()
    batch = DistillationBatch(student, student.detach(), teacher, torch.ones(3, dtype=torch.bool))
    sampled = get_method("vanilla_opd_sampled_token", {"clip_epsilon": None}).loss(batch).token_loss
    sampled_gradient = torch.autograd.grad((student.detach().exp() * sampled).sum(), logits, retain_graph=True)[0]
    exact = (student.exp() * (student - teacher)).sum()
    exact_gradient = torch.autograd.grad(exact, logits)[0]
    torch.testing.assert_close(sampled_gradient, exact_gradient)
    # Differentiating only the observed log p - log q would fail this comparison.
    naive_gradient = student.detach().exp() - tensor([1 / 3, 1 / 3, 1 / 3])
    assert not torch.allclose(sampled_gradient, naive_gradient)


def test_pg_clipping_respects_advantage_sign_and_can_be_disabled():
    ratios = tensor([1.5, 0.5, 1.5, 0.5])
    student = ratios.log().requires_grad_()
    advantage = tensor([2, 2, -2, -2])
    # Arbitrary log probabilities with the desired ratios and log-probability gaps.
    batch = DistillationBatch(student - 4, torch.full((4,), -4.0, dtype=DTYPE), advantage - 4,
                              torch.ones(4, dtype=torch.bool))
    clipped = get_method("vanilla_opd_sampled_token").loss(batch).token_loss
    torch.testing.assert_close(clipped, tensor([-2.4, -1.0, 3.0, 1.6]))
    clipped.sum().backward()
    torch.testing.assert_close(student.grad, tensor([0, -1, 3, 0]))
    unclipped = get_method("vanilla_opd_sampled_token", {"clip_epsilon": None}).loss(batch).token_loss
    torch.testing.assert_close(unclipped, -ratios * advantage)


def test_extrapolation_unit_scale_recovers_vanilla_values_and_gradients():
    batch, logits = complete_batch()
    baseline = get_method("vanilla_opd_sampled_token").loss(batch).token_loss
    output = get_method("exopd", {"lambda": 1}).loss(batch).token_loss
    torch.testing.assert_close(output, baseline)
    expected = torch.autograd.grad(baseline.sum(), logits, retain_graph=True)[0]
    actual = torch.autograd.grad(output.sum(), logits)[0]
    torch.testing.assert_close(actual, expected)


def test_extrapolation_uses_independent_frozen_reference():
    student = tensor([-1.2, -2.0], grad=True)
    old = tensor([-1.0, -2.1], grad=True)
    teacher = tensor([-0.5, -3.0], grad=True)
    reference = tensor([-2.1, -1.7], grad=True)
    batch = DistillationBatch(student, old, teacher, torch.ones(2, dtype=torch.bool), reference_log_probs=reference)
    loss = get_method("exopd", {"lambda": 1.5, "clip_epsilon": None}).loss(batch).token_loss
    advantage = 1.5 * (teacher.detach() - reference.detach()) - (old.detach() - reference.detach())
    torch.testing.assert_close(loss, -(student - old.detach()).exp() * advantage)
    loss.sum().backward()
    assert old.grad is teacher.grad is reference.grad is None


def test_eopd_strict_entropy_gate_and_teacher_only_normalization():
    student_top = tensor([[-1.0, -2.0]] * 3, grad=True)
    teacher_top = tensor([[0.4, 0.2]] * 3).log().requires_grad_()
    entropy = tensor([0.81, 0.8, 0.79], grad=True)
    batch = DistillationBatch(tensor([-1] * 3, grad=True), tensor([-1] * 3), tensor([-1] * 3),
                              torch.ones(3, dtype=torch.bool), student_on_teacher_topk=student_top,
                              teacher_topk_log_probs=teacher_top, teacher_entropy=entropy)
    loss = get_method("eopd").loss(batch).token_loss
    local_q = tensor([2 / 3, 1 / 3])
    expected_fkl = (local_q * (local_q.log() - student_top[0])).sum()
    torch.testing.assert_close(loss, torch.stack([expected_fkl, tensor(0), tensor(0)]))
    loss.sum().backward()
    torch.testing.assert_close(student_top.grad, torch.stack([-local_q, torch.zeros(2, dtype=DTYPE), torch.zeros(2, dtype=DTYPE)]))
    assert teacher_top.grad is entropy.grad is None


def test_aopd_sign_gate_raw_teacher_mass_and_sum_scaling():
    student = tensor([-1, -1, -1], grad=True)
    top = tensor([[-1.4, -2.0]] * 3, grad=True)
    teacher_top = tensor([[0.4, 0.2]] * 3).log().requires_grad_()
    batch = DistillationBatch(student, tensor([-1, -1, -1]), tensor([-0.8, -1, -1.3]),
                              torch.ones(3, dtype=torch.bool), student_on_teacher_topk=top,
                              teacher_topk_log_probs=teacher_top)
    loss = get_method("aopd").loss(batch).token_loss
    raw_q = teacher_top.detach().exp()
    imitation = (raw_q * (teacher_top.detach() - top)).sum(-1)
    torch.testing.assert_close(loss, torch.stack([tensor(-0.2), imitation[1], imitation[2]]))
    loss.sum().backward()
    torch.testing.assert_close(student.grad, tensor([-0.2, 0, 0]))
    torch.testing.assert_close(top.grad, tensor([[0, 0], [-0.4, -0.2], [-0.4, -0.2]]))
    assert teacher_top.grad is None
    scaled = get_method("aopd", {"beta": 0.5}).loss(batch).token_loss
    torch.testing.assert_close(scaled[1:], loss[1:] / 2)
    torch.testing.assert_close(scaled[0], loss[0])


@pytest.mark.parametrize("name", ["eopd", "aopd"])
def test_truncated_fkl_can_have_nonzero_gradient_when_teacher_equals_student(name):
    logits = tensor([1.5, 0.8, -0.3], grad=True)
    student = logits.log_softmax(-1)
    teacher = student.detach()
    batch = DistillationBatch(student[0], teacher[0], teacher[0], torch.tensor(True),
                              student_on_teacher_topk=student[:2], teacher_topk_log_probs=teacher[:2],
                              teacher_entropy=-(teacher.exp() * teacher).sum())
    loss = get_method(name, {"tau": 0}).loss(batch).token_loss
    loss.backward()
    assert logits.grad.abs().sum() > 0
    assert logits.grad[-1] > 0  # Descent reduces excluded-tail mass.
    if name == "aopd":
        torch.testing.assert_close(loss, tensor(0))  # Zero value does not mean zero gradient.


@pytest.mark.parametrize("name", ["vanilla_opd_teacher_topk", "vanilla_opd_student_topk"])
def test_topk_renormalizes_both_sides_and_full_support_recovers_full_rkl(name):
    batch, logits = complete_batch(k=4)
    local = get_method(name).loss(batch).token_loss
    full = (batch.student_full_log_probs.exp() * (batch.student_full_log_probs - batch.teacher_full_log_probs.detach())).sum(-1)
    torch.testing.assert_close(local, full)
    local_grad = torch.autograd.grad(local.sum(), logits, retain_graph=True)[0]
    full_grad = torch.autograd.grad(full.sum(), logits)[0]
    torch.testing.assert_close(local_grad, full_grad)


def test_teacher_and_student_topk_use_their_own_supports():
    batch, _ = complete_batch()
    assert not torch.equal(batch.teacher_topk_ids, batch.student_topk_ids)
    teacher_loss = get_method("vanilla_opd_teacher_topk").loss(batch).token_loss
    student_loss = get_method("vanilla_opd_student_topk").loss(batch).token_loss
    assert not torch.allclose(teacher_loss, student_loss)
    # A constant shift in either support cancels only for doubly normalized RKL.
    shifted = replace(batch, student_on_teacher_topk=batch.student_on_teacher_topk - 3,
                      teacher_topk_log_probs=batch.teacher_topk_log_probs - 2)
    torch.testing.assert_close(get_method("vanilla_opd_teacher_topk").loss(shifted).token_loss, teacher_loss)


@pytest.mark.parametrize("name", ["vanilla_opd_teacher_topk", "vanilla_opd_student_topk"])
def test_single_token_support_has_zero_local_rkl_and_gradient(name):
    batch, logits = complete_batch(k=1)
    output = get_method(name).loss(batch).token_loss
    torch.testing.assert_close(output, torch.zeros_like(output))
    output.sum().backward()
    torch.testing.assert_close(logits.grad, torch.zeros_like(logits.grad))


def test_vopd_baseline_is_old_distribution_and_fully_detached():
    batch, logits = complete_batch()
    old = batch.old_student_topk_log_probs.clone().requires_grad_()
    teacher = batch.teacher_on_student_topk.clone().requires_grad_()
    batch = replace(batch, old_student_topk_log_probs=old, teacher_on_student_topk=teacher)
    output = get_method("vopd", {"clip_epsilon": None}).loss(batch).token_loss
    local_p = old.detach().log_softmax(-1)
    local_q = teacher.detach().log_softmax(-1)
    kl = (local_p.exp() * (local_p - local_q)).sum(-1)
    advantage = batch.teacher_log_probs - batch.old_log_probs + kl
    torch.testing.assert_close(output, -advantage)
    expected = torch.autograd.grad(-(advantage.detach() * batch.student_log_probs).sum(), logits, retain_graph=True)[0]
    output.sum().backward()
    torch.testing.assert_close(logits.grad, expected)
    assert old.grad is teacher.grad is None
    altered_current = replace(batch, student_on_student_topk=torch.randn_like(old))
    torch.testing.assert_close(get_method("vopd").loss(altered_current).token_loss, output)


@pytest.mark.parametrize("baseline", ["topk", "full"])
def test_vopd_baseline_preserves_expected_onpolicy_unclipped_gradient(baseline):
    logits = tensor([1.0, -0.1, 0.4], grad=True)
    student = logits.log_softmax(-1)
    teacher = tensor([0.2, 0.5, 0.3]).log()
    ids = student.detach().topk(2).indices
    batch = DistillationBatch(student, student.detach(), teacher, torch.ones(3, dtype=torch.bool),
                              old_student_topk_log_probs=student.detach()[ids].expand(3, 2),
                              teacher_on_student_topk=teacher[ids].expand(3, 2),
                              old_student_full_log_probs=student.detach().expand(3, 3),
                              teacher_full_log_probs=teacher.expand(3, 3),
                              detached_baseline=(-(student.detach().exp() * (student.detach() - teacher)).sum()).expand(3).clone().requires_grad_())
    weights = student.detach().exp()
    ordinary = (weights * get_method("vanilla_opd_sampled_token", {"clip_epsilon": None}).loss(batch).token_loss).sum()
    centered = (weights * get_method("vopd", {"baseline": baseline, "clip_epsilon": None}).loss(batch).token_loss).sum()
    expected = torch.autograd.grad(ordinary, logits, retain_graph=True)[0]
    actual, baseline_gradient = torch.autograd.grad(centered, (logits, batch.detached_baseline), allow_unused=True)
    torch.testing.assert_close(actual, expected)
    assert batch.detached_baseline.is_leaf
    assert baseline_gradient is None


@pytest.mark.parametrize("name", ALL_METHODS)
def test_masked_nan_features_do_not_pollute_loss_or_gradients(name):
    batch, logits = complete_batch(shape=(3,))
    batch.mask[1] = False
    for f in fields(batch):
        value = getattr(batch, f.name)
        if value is not None and value.is_floating_point():
            mask = batch.mask.unsqueeze(-1) if value.ndim == 2 else batch.mask
            setattr(batch, f.name, torch.where(mask, value, torch.full_like(value, float("nan"))))
    output = get_method(name).loss(batch).token_loss
    assert output[1] == 0
    output.sum().backward()
    assert torch.isfinite(logits.grad).all()
    torch.testing.assert_close(logits.grad[1], torch.zeros_like(logits.grad[1]))


@pytest.mark.parametrize("name", ALL_METHODS)
def test_all_masked_tokens_have_zero_loss_and_zero_gradient(name):
    batch, logits = complete_batch()
    batch.mask.zero_()
    output = get_method(name).loss(batch).token_loss
    torch.testing.assert_close(output, torch.zeros_like(output))
    output.sum().backward()
    torch.testing.assert_close(logits.grad, torch.zeros_like(logits.grad))


def test_missing_misaligned_and_nonfinite_features_fail_explicitly():
    batch, _ = complete_batch()
    with pytest.raises(ValueError, match="requires feature 'teacher_entropy'"):
        get_method("eopd").loss(replace(batch, teacher_entropy=None))
    with pytest.raises(ValueError, match="support shapes differ"):
        get_method("vanilla_opd_teacher_topk").loss(replace(batch, teacher_topk_log_probs=batch.teacher_topk_log_probs[..., :1]))
    with pytest.raises(ValueError, match="must equal token shape"):
        get_method("vanilla_opd_sampled_token").loss(replace(batch, mask=torch.ones(2, dtype=torch.bool)))
    with pytest.raises(FloatingPointError, match="non-finite"):
        get_method("vanilla_opd_sampled_token").loss(replace(batch, teacher_log_probs=torch.full((2, 3), float("nan"))))


@pytest.mark.parametrize("name,config", [
    ("vopd", {"baseline": "current_student"}), ("exopd", {"lambda": 0}),
    ("eopd", {"tau": -1}), ("aopd", {"beta": -1}), ("vanilla_opd_sampled_token", {"clip_epsilon": 1.2}),
])
def test_invalid_parameters_fail(name, config):
    with pytest.raises(ValueError):
        get_method(name, config)


def test_explicit_plugin_adds_a_method_without_editing_registry(monkeypatch, tmp_path):
    import opd.methods.registry as registry

    # Keep the temporary test plugin out of later matrix/configuration tests.
    monkeypatch.setattr(registry, "_METHODS", dict(registry._METHODS))
    module = tmp_path / "example_opd_plugin.py"
    module.write_text(
        "from opd.methods import DistillationMethod, register_method\n"
        "@register_method('example_plugin')\n"
        "class Example(DistillationMethod):\n"
        "    defaults = {'scale': 2.0}\n"
        "    def _loss(self, batch):\n"
        "        return batch.student_log_probs * self.config.get('scale'), {}\n"
    )
    monkeypatch.syspath_prepend(str(tmp_path))
    load_method_plugin("example_opd_plugin")
    method = get_method("example_plugin", {"scale": 3})
    assert isinstance(method, DistillationMethod)
    batch, _ = complete_batch()
    torch.testing.assert_close(method.loss(batch).token_loss, batch.student_log_probs * 3)
