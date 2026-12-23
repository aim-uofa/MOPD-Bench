"""Native MOPD formula, gradient, worker and checkpoint regression checks."""

from types import SimpleNamespace

import pytest
import torch

from opd.methods import DistillationBatch, get_method
from opd.scoring.multi_teacher import centered_displacement, expert_align, latent_rewards, mixed_log_target, trust_weights
from opd.scoring.representations import representation_mask, representation_penalty, selected_representations
from opd.training.native_mopd import configure_native, preparation_batches, worker_class
from opd.training.native_worker import NativeMOPDWorker, reward_scale


def test_expert_align_filters_opposed_and_zero_directions():
    p = torch.tensor([[-2., -3.], [-2., -3.]], dtype=torch.float64)
    base = torch.tensor([[-3., -4.], [-3., -4.]], dtype=torch.float64)
    q = torch.tensor([[[-1., -2.], [-2.5, -3.5], [-3., -4.]],
                      [[-2.5, -3.5], [-2.5, -3.5], [-3., -4.]]], dtype=torch.float64, requires_grad=True)
    weights = expert_align(p, q, base)
    torch.testing.assert_close(weights, torch.tensor([[1., 0., 0.], [0., 0., 0.]], dtype=torch.float64))
    assert not weights.requires_grad
    torch.testing.assert_close(expert_align(p, q, base, weighting="uniform"), weights)


def test_router_matches_weighted_advantage_pg_and_detaches_routes():
    logits = torch.tensor([0.3, -0.2, 0.6], dtype=torch.float64, requires_grad=True)
    logp = logits.log_softmax(-1)
    adv = torch.tensor([2., -1., 0.], dtype=torch.float64, requires_grad=True)
    batch = DistillationBatch(logp, logp.detach(), logp.detach(), torch.tensor([1, 1, 1]), routed_advantage=adv)
    result = get_method("mopd_router").loss(batch)
    expected = -((logp - logp.detach()).exp() * adv.detach()).sum()
    torch.testing.assert_close(result.token_loss.sum(), expected)
    a = torch.autograd.grad(result.token_loss.sum(), logits, retain_graph=True)[0]
    b = torch.autograd.grad(expected, logits)[0]
    torch.testing.assert_close(a, b)
    assert adv.grad is None


def test_trust_centering_calibration_power_and_geometric_target():
    q = torch.tensor([[[-2., -1., -3.], [-1., -3., -2.]]], dtype=torch.float64, requires_grad=True)
    ref = torch.tensor([[-1.5, -2., -3.]], dtype=torch.float64, requires_grad=True)
    rho = centered_displacement(q, ref)
    torch.testing.assert_close(rho, centered_displacement(q + torch.tensor([[[4.], [-2.]]]), ref + 7))
    scales = torch.tensor([1., 2.], dtype=torch.float64)
    w = trust_weights(rho, scales, 7)
    expected = (rho / scales).pow(7)
    torch.testing.assert_close(w, expected / expected.sum(-1, keepdim=True))
    assert not rho.requires_grad and not w.requires_grad
    mixed = mixed_log_target(q, w)
    p_logits = torch.tensor([[0.4, 0.1, -0.2]], dtype=torch.float64, requires_grad=True)
    p = p_logits.log_softmax(-1)
    batch = DistillationBatch(p[:, 0], p[:, 0].detach(), p[:, 0].detach(), torch.ones(1),
                             student_on_student_topk=p, mixed_teacher_topk_log_probs=mixed)
    loss = get_method("trust_mopd").loss(batch).token_loss.sum()
    weighted_kl = (w * (p.exp().unsqueeze(-2) * (p.unsqueeze(-2) - q.detach().log_softmax(-1))).sum(-1)).sum()
    g1 = torch.autograd.grad(loss, p_logits, retain_graph=True)[0]
    g2 = torch.autograd.grad(weighted_kl, p_logits)[0]
    torch.testing.assert_close(g1, g2)
    assert q.grad is ref.grad is None


def test_trust_zero_and_extreme_scores_are_finite():
    rho = torch.tensor([[0., 0.], [0., 1e30]])
    w = trust_weights(rho, torch.ones(2), 7)
    torch.testing.assert_close(w, torch.tensor([[.5, .5], [0., 1.]]))
    with pytest.raises(ValueError, match="Calibration scales"):
        trust_weights(rho, torch.tensor([0., 1.]))


def test_latent_rewards_unbiased_domain_scale_excludes_padding(monkeypatch):
    p = torch.tensor([[[.7, .2], [.3, .5]], [[.2, .6], [float("nan"), float("nan")]]], dtype=torch.float64).log()
    q = torch.tensor([[[.1, .8], [.6, .1]], [[.5, .2], [float("nan"), float("nan")]]], dtype=torch.float64).log()
    mask = torch.tensor([[1, 1], [1, 0]])
    r = latent_rewards(p, q, mask)
    expected = p[mask.bool()].softmax(-1) * (q[mask.bool()] - p[mask.bool()])
    torch.testing.assert_close(r[mask.bool()], expected)
    sigma = reward_scale(r, mask)
    torch.testing.assert_close(sigma, expected.flatten().std())
    # Simulate another rank, including unequal valid lengths.
    import opd.training.native_worker as module
    other = torch.tensor([.1, -.8], dtype=torch.float64)
    monkeypatch.setattr(module, "sum_across_ranks", lambda x: x.add_(torch.tensor([other.sum(), other.square().sum(), 2.])))
    torch.testing.assert_close(reward_scale(r, mask), torch.cat([expected.flatten(), other]).std())


@pytest.mark.parametrize("alpha", [0., .5, 1.])
def test_latent_loss_crossfade_fixed_advantages_and_gradients(alpha):
    p = torch.tensor([[-1., -2.]], dtype=torch.float64, requires_grad=True)
    adv = torch.tensor([[2., -3.]], dtype=torch.float64, requires_grad=True)
    rep = torch.tensor([.4], dtype=torch.float64, requires_grad=True)
    batch = DistillationBatch(p[:, 0], p[:, 0].detach(), p[:, 0].detach(), torch.ones(1),
        student_on_student_topk=p, fixed_topk_advantages=adv, latent_rep_loss=rep,
        latent_token_weight=torch.tensor([alpha], dtype=torch.float64))
    loss = get_method("latent_mopd").loss(batch).token_loss
    loss.sum().backward()
    torch.testing.assert_close(p.grad, -alpha * adv.detach())
    torch.testing.assert_close(rep.grad, torch.tensor([1-alpha], dtype=torch.float64))
    assert adv.grad is None


class SmallDecoder(torch.nn.Module):
    def __init__(self, width=4):
        super().__init__()
        self.config = SimpleNamespace(hidden_size=width)
        self.embed_tokens = torch.nn.Embedding(8, width)
        self.layers = torch.nn.ModuleList([torch.nn.Linear(width, width) for _ in range(4)])
        self.norm = torch.nn.LayerNorm(width)

    def forward(self, tokens):
        from torch.utils.checkpoint import checkpoint
        value = self.embed_tokens(tokens)
        outputs = []
        for layer in self.layers:
            value = checkpoint(layer, value, use_reentrant=False) if self.training else layer(value)
            outputs.append(value)
        value = self.norm(value)
        return value, outputs


def test_selected_hidden_states_align_preceding_positions_and_backpropagate():
    model = SmallDecoder()
    tokens = torch.tensor([[1, 2, 3, 4, 5]])
    with selected_representations(model, 3, 3) as states:
        last, layers = model(tokens)
    torch.testing.assert_close(states[0], layers[-3][:, 1:4])
    torch.testing.assert_close(states[1], layers[-2][:, 1:4])
    torch.testing.assert_close(states[2], last[:, 1:4])
    teacher = {k: torch.randn_like(v, requires_grad=True) for k, v in states.items()}
    mask = torch.tensor([[True, False, True]])
    penalty = representation_penalty(states, teacher, mask)
    assert penalty[0, 1] == 0
    penalty.sum().backward()
    assert model.embed_tokens.weight.grad.abs().sum() > 0
    assert all(x.grad is None for x in teacher.values())
    assert all(not module._forward_hooks for module in model.modules())


def test_last_valid_position_scope_and_layer_average():
    mask = torch.tensor([[1, 0, 1, 1, 0]])
    selected = representation_mask(mask, 2)
    assert selected.tolist() == [[False, False, True, True, False]]
    s = torch.randn(1, 5, 3, requires_grad=True)
    t = torch.randn(1, 5, 3)
    single = representation_penalty({0: s}, {0: t}, selected)
    multiple = representation_penalty({0: s, 1: s, 2: s}, {0: t, 1: t, 2: t}, selected)
    torch.testing.assert_close(single, multiple)


def native_harness(monkeypatch, name):
    from test_scoring import worker_harness, worker_data, TinyActor
    import opd.training.native_worker as module
    worker, shared = worker_harness(monkeypatch, name)
    worker.__class__ = NativeMOPDWorker
    monkeypatch.setattr(module, "get_torch_device", lambda: SimpleNamespace(current_device=lambda: "cpu"))
    monkeypatch.setattr(shared.dist, "all_reduce", lambda x: None)
    monkeypatch.setattr(shared.dist, "get_world_size", lambda: 1)
    worker._rank = 0
    worker.pool_paths = ["/teacher-a", "/teacher-b"]
    worker._active_teacher_path = "/teacher-a"
    worker._teacher_cache = {"/teacher-a": worker.teacher, "/teacher-b": TinyActor([-.7, .9, .1]).requires_grad_(False)}
    worker.reference = TinyActor([.1, -.1, .2]).requires_grad_(False)
    worker.native = {"version": 1, "teacher_pool": worker.pool_paths, "reference": "/reference"}
    worker.teacher_updates = dict.fromkeys(worker.pool_paths, 0)
    worker.prepared = name != "trust_mopd"
    worker.scales = None
    worker._calibration_sum = worker._calibration_count = None
    worker._ridge_xx = worker._ridge_xy = None
    worker.projector = worker.projector_optimizer = None
    data = worker_data(worker, [[0, 1, 2], [1, 0, 2]], [[1, 1, 1], [1, 0, 0]])
    del data.batch["old_log_probs"], data.batch["teacher_log_probs"]
    if name == "latent_mopd":
        worker.reference = None
        worker.latent = worker.method.latent_settings
        def hidden(model, mb, layers):
            logits = worker._forward(model, mb)
            return logits, {i: logits for i in range(layers)}
        worker._hidden_forward = hidden
    return worker, data


@pytest.mark.parametrize("name", ["mopd_router", "trust_mopd", "latent_mopd"])
def test_native_worker_scores_updates_and_restores_state(monkeypatch, tmp_path, name):
    worker, data = native_harness(monkeypatch, name)
    if name == "trust_mopd":
        with pytest.raises(RuntimeError, match="preparation"):
            worker.score_batch(data)
        worker.prepare_method_batch(data)
        worker.finish_preparation()
        assert worker.scales.shape == (2,)
    before = worker.actor_module_fsdp.logits.detach().clone()
    scores = worker.score_batch(data)
    assert scores.batch["student_topk_ids"].shape[-1] == 2
    output = worker.update_opd(data.union(scores))
    assert output.meta_info["metrics"]["optimizer_updates"] == 1
    assert worker.teacher_updates == {"/teacher-a": 1, "/teacher-b": 0}
    assert not torch.equal(before, worker.actor_module_fsdp.logits)
    assert all(p.grad is None for model in worker._teacher_cache.values() for p in model.parameters())
    path = tmp_path / "method_state.pt"
    worker.save_method_state(str(path))
    other, _ = native_harness(monkeypatch, name)
    other.load_method_state(str(path), worker.teacher_updates)
    assert other.prepared and other.teacher_updates == worker.teacher_updates
    if worker.scales is not None:
        torch.testing.assert_close(other.scales, worker.scales)
    other.opd_config["top_k"] = 3
    with pytest.raises(ValueError, match="identity"):
        other.load_method_state(str(path), worker.teacher_updates)


def cross_family_harness(monkeypatch):
    worker, data = native_harness(monkeypatch, "latent_mopd")
    worker.method = get_method("latent_mopd", {"regime": "cross_family"})
    worker.latent = worker.method.latent_settings
    # Same tokenizer/logit vocabulary, genuinely different representation widths.
    original_hidden = worker._hidden_forward
    def hidden(model, mb, layers):
        logits, states = original_hidden(model, mb, layers)
        if model is not worker.actor_module_fsdp:
            states = {key: torch.cat([value, value[..., :2]], -1) for key, value in states.items()}
        return logits, states
    worker._hidden_forward = hidden
    worker.projector = torch.nn.Linear(3, 5, bias=False)
    worker.projector_optimizer = torch.optim.AdamW(worker.projector.parameters(), lr=.1)
    worker.prepared = False
    return worker, data


def test_cross_family_ridge_joint_update_and_optimizer_resume(monkeypatch, tmp_path):
    worker, data = cross_family_harness(monkeypatch)
    worker.prepare_method_batch(data)
    xx, xy = worker._ridge_xx.clone(), worker._ridge_xy.clone()
    expected = torch.linalg.solve(xx + .003 * torch.eye(3, dtype=torch.float64), xy).T.float()
    worker.finish_preparation()
    assert worker.projector.weight.shape == (5, 3)
    torch.testing.assert_close(worker.projector.weight, expected)
    assert worker._ridge_xx is worker._ridge_xy is None
    # Perturb the calibrated map so the joint gradient is measurably nonzero.
    with torch.no_grad():
        worker.projector.weight[0, 0] += .2
    before = worker.projector.weight.detach().clone()
    scores = worker.score_batch(data)
    worker.update_opd(data.union(scores))
    assert not torch.equal(before, worker.projector.weight)
    assert worker.projector_optimizer.state[worker.projector.weight]["step"] == 1
    path = tmp_path / "method_state.pt"
    worker.save_method_state(str(path))
    other, fresh_data = cross_family_harness(monkeypatch)
    other.load_method_state(str(path), worker.teacher_updates)
    torch.testing.assert_close(other.projector.weight, worker.projector.weight)
    for key, value in worker.projector_optimizer.state[worker.projector.weight].items():
        torch.testing.assert_close(other.projector_optimizer.state[other.projector.weight][key], value)
    with pytest.raises(ValueError, match="clocks"):
        other.load_method_state(str(path), dict.fromkeys(worker.pool_paths, 0))
    # Restoring the actor alongside the method sidecar must reproduce the next update.
    other.actor_module_fsdp.load_state_dict(worker.actor_module_fsdp.state_dict())
    other.actor_optimizer.load_state_dict(worker.actor_optimizer.state_dict())
    other.actor_lr_scheduler.load_state_dict(worker.actor_lr_scheduler.state_dict())
    prepared = fresh_data.union(worker.score_batch(fresh_data))
    worker.update_opd(prepared)
    other.update_opd(prepared)
    torch.testing.assert_close(other.actor_module_fsdp.logits, worker.actor_module_fsdp.logits)
    torch.testing.assert_close(other.projector.weight, worker.projector.weight)


def test_trust_calibration_is_global_token_weighted_and_frozen(monkeypatch, tmp_path):
    import opd.training.native_worker as module
    worker, data = native_harness(monkeypatch, "trust_mopd")
    worker.prepare_method_batch(data)
    assert worker._calibration_count == 4  # two masked positions do not contribute
    local_total = worker._calibration_sum.clone()
    remote_total, remote_count = torch.tensor([3., 5.]), 3
    def reduce(value):
        value.add_(remote_total if value.ndim else remote_count)
        return value
    monkeypatch.setattr(module, "sum_across_ranks", reduce)
    worker.finish_preparation()
    torch.testing.assert_close(worker.scales, ((local_total + remote_total) / 7).float())
    with pytest.raises(RuntimeError, match="already complete"):
        worker.prepare_method_batch(data)
    path = tmp_path / "state.pt"
    worker.save_method_state(str(path))
    state = torch.load(path, weights_only=True)
    state["scales"][0] = 0
    torch.save(state, path)
    with pytest.raises(ValueError, match="calibration scales"):
        worker.load_method_state(str(path), worker.teacher_updates)


def test_latent_crossfade_uses_teacher_local_clock(monkeypatch):
    worker, data = native_harness(monkeypatch, "latent_mopd")
    worker.teacher_updates["/teacher-a"] = 5
    torch.testing.assert_close(worker.score_batch(data).batch["latent_token_weight"], torch.full((2, 3), .5))
    worker._active_teacher_path = "/teacher-b"
    assert worker.score_batch(data).batch["latent_token_weight"].sum() == 0
    worker.teacher_updates["/teacher-b"] = 20
    assert worker.score_batch(data).batch["latent_token_weight"].min() == 1


def test_checkpoint_retention_does_not_replace_complete_save_with_missing_method_state(tmp_path):
    import json
    from test_checkpoints import complete_checkpoint
    from opd.training.mopd_runner import prune_checkpoints
    identity = {"world_size": 1, "method": "trust_mopd", "native_mopd": {"version": 1}}
    checkpoints = [complete_checkpoint(tmp_path, step) for step in (1, 2, 3)]
    for step, path in enumerate(checkpoints, 1):
        (path / "runner.json").write_text(json.dumps({"step": step, "identity": identity}))
    (checkpoints[0] / "method_state.pt").write_bytes(b"complete")
    # Missing or empty sidecars are incomplete, even if actor/HF/runner.json exist.
    (checkpoints[2] / "method_state.pt").touch()
    prune_checkpoints(checkpoints[0].parent, 1, identity)
    assert all(path.exists() for path in checkpoints)
    (checkpoints[1] / "method_state.pt").write_bytes(b"complete")
    prune_checkpoints(checkpoints[0].parent, 1, identity)
    assert not checkpoints[0].exists() and checkpoints[1].exists() and checkpoints[2].exists()


def test_native_configuration_keeps_shared_settings_and_requires_reference(tmp_path):
    from omegaconf import OmegaConf
    from opd.mopd import parser
    from opd.training.mopd_runner import make_config
    from opd.training.schedule import DomainRoute
    routes = [DomainRoute("math", "/teacher-a"), DomainRoute("code", "/teacher-b")]
    common = ["train", "--project-root", str(tmp_path), "--student", "/student", "--domains", "math,code",
              "--teacher", "math=/teacher-a", "--teacher", "code=/teacher-b", "--run-name", "native_config_test"]
    old = make_config(parser().parse_args(common), routes)
    assert "native_mopd" not in old.actor_rollout_ref.opd
    for name in ("latent_mopd", "mopd_router", "trust_mopd"):
        args = parser().parse_args([*common, "--method", name, "--reference", "/reference"])
        new = make_config(args, routes)
        assert new.actor_rollout_ref.opd.top_k == 32
        for key in ("data", "actor_rollout_ref.actor", "actor_rollout_ref.rollout", "trainer", "mopd.validation"):
            assert OmegaConf.to_container(OmegaConf.select(new, key)) == OmegaConf.to_container(OmegaConf.select(old, key))
        assert worker_class(name) is NativeMOPDWorker
    for name in ("mopd_router", "trust_mopd"):
        args = parser().parse_args([*common, "--method", name])
        with pytest.raises(ValueError, match="reference"):
            make_config(args, routes)
    from opd.training.worker import OPDWorker
    assert worker_class("vanilla_opd_sampled_token") is OPDWorker


@pytest.mark.parametrize("name,config", [
    ("mopd_router", {"weighting": "bad"}), ("mopd_router", {"alignment_epsilon": float("nan")}),
    ("trust_mopd", {"gamma": 0}), ("trust_mopd", {"calibration_batches": 0}),
    ("latent_mopd", {"layers": 0}), ("latent_mopd", {"regime": "bad"}),
    ("latent_mopd", {"rep_coefficient": float("nan")}),
    ("latent_mopd", {"ridge_batches": None}), ("latent_mopd", {"ridge_coefficient": None}),
])
def test_invalid_native_options(name, config):
    with pytest.raises(ValueError):
        get_method(name, config)
