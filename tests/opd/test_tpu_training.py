"""Unit tests for 8-chip / multi-host TPU training adaptation."""

from __future__ import annotations

from types import SimpleNamespace
import os
from pathlib import Path
import random

import numpy as np
from omegaconf import OmegaConf
import pytest
import torch

from opd.launch import _default_tpu_chips, configure_gpus
from opd.methods import DistillationBatch, get_method
from opd.methods.base import _is_concrete_tensor
from opd.models import _gcs_blob_location
from opd.training.mopd_runner import prune_checkpoints
from opd.training.tpu_worker import (
    TPUOPDWorker,
    _cleanup_orphan_stage_dirs,
    _detect_auto_tpu_max_hbm_mib,
    _gcs_location,
    _is_tmpfs_mount,
    _local_stage_base,
    _prompt_bucket,
    _save_large_file_zero_fuse,
    _torch_load_zero_fuse,
)


class _FakeTracer:
    pass


class _TracerLikeTensor(torch.Tensor):
    @staticmethod
    def __new__(cls, data: torch.Tensor):
        obj = torch.Tensor._make_subclass(cls, data, data.requires_grad)
        obj._elem = _FakeTracer()
        return obj


def test_concrete_tensor_guard_preserves_eager_validation_and_skips_tracers():
    normal = torch.ones((2, 4))
    assert _is_concrete_tensor(normal) is True

    traced = _TracerLikeTensor(torch.ones((2, 4)))
    assert _is_concrete_tensor(traced) is False

    method = get_method("vanilla_opd_sampled_token", {})
    bad_mask = torch.tensor([[0.0, 2.0]])
    with pytest.raises(ValueError, match="mask must contain only zero and one"):
        method.loss(
            DistillationBatch(
                student_log_probs=torch.zeros((1, 2)),
                old_log_probs=torch.zeros((1, 2)),
                teacher_log_probs=torch.zeros((1, 2)),
                mask=bad_mask,
            )
        )


def test_tpu_launch_infers_eight_chips_without_cuda(monkeypatch):
    monkeypatch.setenv("OPD_REQUIRE_TPU", "1")
    monkeypatch.delenv("MOPD_PAIR_HOSTNAMES", raising=False)
    monkeypatch.setenv("TPU_HOST_BOUNDS", "1,1,2")
    monkeypatch.setenv("TPU_CHIPS_PER_HOST_BOUNDS", "2,2,1")
    monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)
    monkeypatch.delenv("GPU_ID", raising=False)

    assert _default_tpu_chips() == 8
    args = SimpleNamespace(command="train", gpus=None)
    configure_gpus(args)
    assert args.gpus == 8
    assert "CUDA_VISIBLE_DEVICES" not in os.environ

    monkeypatch.setenv("TPU_HOST_BOUNDS", "4,4,1")
    monkeypatch.setenv("MOPD_PAIR_HOSTNAMES", "tpu-host-0,tpu-host-1")
    assert _default_tpu_chips() == 8


def test_prompt_bucket_powers_of_two():
    assert _prompt_bucket(1) == 64
    assert _prompt_bucket(64) == 64
    assert _prompt_bucket(65) == 128
    assert _prompt_bucket(1500) == 2048
    assert _prompt_bucket(2048) == 2048


class _TinyDummyConfig:
    def can_generate(self):
        return False

    def save_pretrained(self, path: str):
        (Path(path) / "config.json").write_text('{"model_type": "dummy"}\n')


class _TinyDummyTokenizer:
    def save_pretrained(self, path: str):
        p = Path(path)
        (p / "tokenizer_config.json").write_text('{"tokenizer_class": "Dummy"}\n')
        (p / "tokenizer.json").write_text('{"version": "1.0"}\n')


class _TinyActor(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.l1 = torch.nn.Linear(4, 6)
        self.l2 = torch.nn.Linear(6, 3)
        self.config = _TinyDummyConfig()

    def can_generate(self):
        return False

    def forward(self, x):
        return self.l2(torch.tanh(self.l1(x)))


def _make_dummy_worker(rank: int, world_size: int, model_src: Path, monkeypatch) -> TPUOPDWorker:
    monkeypatch.setenv("WORLD_SIZE", str(world_size))
    monkeypatch.setenv("RANK", str(rank))
    monkeypatch.setenv("LOCAL_RANK", "0")
    monkeypatch.setenv("MASTER_ADDR", "127.0.0.1")
    monkeypatch.setenv("MASTER_PORT", "29500")
    cfg = OmegaConf.create({"actor": {"checkpoint": {"contents": ["model", "optimizer", "extra", "hf_model"]}}})
    w = TPUOPDWorker(config=cfg, role="actor_rollout")
    assert w.rank == rank and w.world_size == world_size
    w._model_path = str(model_src)
    w.actor_module = _TinyActor()
    w._checkpoint_dtypes = {k: torch.bfloat16 for k in w.actor_module.state_dict()}
    w.actor_optimizer = torch.optim.AdamW(w.actor_module.parameters(), lr=1e-3)
    w.actor_lr_scheduler = torch.optim.lr_scheduler.LambdaLR(w.actor_optimizer, lambda _: 1.0)
    w.tokenizer = _TinyDummyTokenizer()
    w._synced = 0
    w._sync_student_to_tpu_and_vllm = lambda: setattr(w, "_synced", w._synced + 1) or 0.0
    return w


def test_tpu_worker_dual_host_checkpoint_roundtrip_and_pruning(tmp_path: Path, monkeypatch):
    model_src = tmp_path / "src_model"
    model_src.mkdir()
    (model_src / "chat_template.jinja").write_text("{{ messages }}")

    torch.manual_seed(42)
    w0 = _make_dummy_worker(0, 2, model_src, monkeypatch)
    w1 = _make_dummy_worker(1, 2, model_src, monkeypatch)
    w1.actor_module.load_state_dict(w0.actor_module.state_dict())

    # Step both workers identically so AdamW state is populated.
    x = torch.randn(2, 4)
    for w in (w0, w1):
        loss = w.actor_module(x).sum()
        loss.backward()
        w.actor_optimizer.step()
        w.actor_lr_scheduler.step()
        w.actor_optimizer.zero_grad(set_to_none=True)

    ckpt_root = tmp_path / "checkpoints"
    identity = {"routes": [{"domain": "math", "teacher": "/t"}], "method": "vanilla_opd_sampled_token", "world_size": 2}

    for step in (1, 2):
        step_dir = ckpt_root / f"global_step_{step}"
        w0.save_checkpoint(str(step_dir / "actor"), None, step)
        w1.save_checkpoint(str(step_dir / "actor"), None, step)
        (step_dir / "runner.json").write_text(
            f'{{"step": {step}, "identity": {{"routes": [{{"domain": "math", "teacher": "/t"}}], "method": "vanilla_opd_sampled_token", "world_size": 2}}}}\n'
        )

    # Prune with keep=1 should keep global_step_2 and remove global_step_1.
    prune_checkpoints(ckpt_root, keep=1, identity=identity)
    assert not (ckpt_root / "global_step_1").exists()
    assert (ckpt_root / "global_step_2" / "actor" / "huggingface" / "model.safetensors").is_file()

    # Fresh workers load global_step_2 and recover exact FP32 weights + optimizer step.
    torch.manual_seed(999)
    r0 = _make_dummy_worker(0, 2, model_src, monkeypatch)
    r1 = _make_dummy_worker(1, 2, model_src, monkeypatch)
    r0.load_checkpoint(str(ckpt_root / "global_step_2" / "actor"))
    r1.load_checkpoint(str(ckpt_root / "global_step_2" / "actor"))

    for k, v in w0.actor_module.state_dict().items():
        assert torch.equal(v, r0.actor_module.state_dict()[k])
        assert torch.equal(v, r1.actor_module.state_dict()[k])
    assert r0._synced == 1 and r1._synced == 1
    steps_loaded = [int(s["step"]) for s in r0.actor_optimizer.state.values()]
    assert steps_loaded and all(s == 1 for s in steps_loaded)


def test_zero_fuse_checkpoint_helpers_local_roundtrip(tmp_path: Path):
    payload = {"weight": torch.arange(12, dtype=torch.float32).reshape(3, 4), "step": 6}
    dst = tmp_path / "shard.pt"
    _save_large_file_zero_fuse(lambda p: torch.save(payload, p), dst)
    assert dst.is_file()
    loaded = _torch_load_zero_fuse(dst)
    assert loaded["step"] == 6
    assert torch.equal(loaded["weight"], payload["weight"])


def test_mount_agnostic_gcsfuse_resolution_and_stage_dir(tmp_path: Path, monkeypatch):
    mounts = tmp_path / "mounts"
    # 1. Generic whole-bucket gcsfuse mount on any cluster (no OPD_GCSFUSE_ROOT needed).
    monkeypatch.delenv("OPD_GCSFUSE_ROOT", raising=False)
    mounts.write_text("my-tpu-bucket /mnt/custom_gcs fuse.gcsfuse rw 0 0\n")
    assert _gcs_location(Path("/mnt/custom_gcs/exp/ckpt.pt"), mounts) == ("my-tpu-bucket", "exp/ckpt.pt")
    assert _gcs_blob_location(Path("/mnt/custom_gcs/models/m/model.safetensors"), mounts) == (
        "my-tpu-bucket",
        "models/m/model.safetensors",
    )

    # 2. Subpath mount overridden via OPD_GCSFUSE_ROOT (e.g. K8s PVC subPath).
    monkeypatch.setenv("OPD_GCSFUSE_ROOT", "/cluster_vol")
    mounts.write_text("prod-bucket /cluster_vol/user/train fuse.gcsfuse rw 0 0\n")
    assert _gcs_location(Path("/cluster_vol/user/train/ckpt/a.pt"), mounts) == ("prod-bucket", "user/train/ckpt/a.pt")
    assert _gcs_blob_location(Path("/cluster_vol/user/train/m/model.safetensors"), mounts) == (
        "prod-bucket",
        "user/train/m/model.safetensors",
    )

    # 3. Local / non-gcsfuse filesystem returns None cleanly on any cluster.
    mounts.write_text("/dev/nvme0n1 /mnt/local_ssd ext4 rw 0 0\n")
    assert _gcs_location(Path("/mnt/local_ssd/ckpt/a.pt"), mounts) is None
    assert _gcs_blob_location(Path("/mnt/local_ssd/m/model.safetensors"), mounts) is None

    # 4. _local_stage_base prefers OPD_STAGE_DIR (e.g. /dev/shm/mopd-stage) over TMPDIR.
    monkeypatch.setenv("TMPDIR", "/tmp/mopd-tmp")
    monkeypatch.delenv("OPD_STAGE_DIR", raising=False)
    assert _local_stage_base() == Path("/tmp/mopd-tmp")
    monkeypatch.setenv("OPD_STAGE_DIR", "/dev/shm/mopd-stage")
    assert _local_stage_base() == Path("/dev/shm/mopd-stage")



def test_slim_old_checkpoints_preserves_hf_exports_and_removes_old_pt_shards(tmp_path: Path, monkeypatch):
    from opd.mopd import parser

    parsed = parser().parse_args([
        "train", "--project-root", str(tmp_path), "--student", "/s",
        "--domains", "math", "--teacher", "math=/t",
        "--save-every", "20", "--keep-checkpoints", "1", "--slim-old-checkpoints",
    ])
    assert parsed.slim_old_checkpoints is True

    model_src = tmp_path / "src_model"
    model_src.mkdir()
    w0 = _make_dummy_worker(0, 2, model_src, monkeypatch)
    w1 = _make_dummy_worker(1, 2, model_src, monkeypatch)
    w1.actor_module.load_state_dict(w0.actor_module.state_dict())

    x = torch.randn(2, 4)
    for w in (w0, w1):
        w.actor_module(x).sum().backward()
        w.actor_optimizer.step()
        w.actor_optimizer.zero_grad(set_to_none=True)

    ckpt_root = tmp_path / "checkpoints"
    identity = {"routes": [{"domain": "math", "teacher": "/t"}], "method": "vanilla_opd_sampled_token", "world_size": 2}

    for step in (20, 40):
        step_dir = ckpt_root / f"global_step_{step}"
        w0.save_checkpoint(str(step_dir / "actor"), None, step)
        w1.save_checkpoint(str(step_dir / "actor"), None, step)
        (step_dir / "runner.json").write_text(
            f'{{"step": {step}, "identity": {{"routes": [{{"domain": "math", "teacher": "/t"}}], "method": "vanilla_opd_sampled_token", "world_size": 2}}}}\n'
        )
        prune_checkpoints(ckpt_root, keep=1, identity=identity, slim_only=True)

    assert (ckpt_root / "global_step_20" / "actor" / "huggingface" / "model.safetensors").is_file()
    assert not list((ckpt_root / "global_step_20" / "actor").glob("*.pt"))
    assert (ckpt_root / "global_step_40" / "actor" / "huggingface" / "model.safetensors").is_file()
    assert len(list((ckpt_root / "global_step_40" / "actor").glob("*.pt"))) == 6


def test_latent_mopd_skips_python_bool_check_on_tracers_and_rejects_bad_eager_alpha():
    m = get_method("latent_mopd")
    p = _TracerLikeTensor(torch.tensor([[-1.0, -2.0]]))
    adv = _TracerLikeTensor(torch.tensor([[0.5, -0.5]]))
    rep = _TracerLikeTensor(torch.tensor([0.2]))
    alpha = _TracerLikeTensor(torch.tensor([0.3]))
    msk = _TracerLikeTensor(torch.ones(1))
    out = m.loss(
        DistillationBatch(
            p[:, 0], p[:, 0], p[:, 0], msk,
            student_on_student_topk=p,
            fixed_topk_advantages=adv,
            latent_rep_loss=rep,
            latent_token_weight=alpha,
        )
    )
    assert out.token_loss.shape == (1,)

    with pytest.raises(ValueError, match="latent token weight"):
        m.loss(
            DistillationBatch(
                torch.zeros(1), torch.zeros(1), torch.zeros(1), torch.ones(1),
                student_on_student_topk=torch.zeros((1, 2)),
                fixed_topk_advantages=torch.zeros((1, 2)),
                latent_rep_loss=torch.zeros(1),
                latent_token_weight=torch.tensor([1.5]),
            )
        )


def test_tpu_native_worker_dispatch_calibration_ridge_and_sidecar_roundtrip(tmp_path: Path, monkeypatch):
    from opd.training.tpu_worker import TPUNativeMOPDWorker, tpu_worker_class

    assert tpu_worker_class("vanilla_opd_sampled_token") is TPUOPDWorker
    for m_name in ("mopd_router", "trust_mopd", "latent_mopd"):
        assert tpu_worker_class(m_name) is TPUNativeMOPDWorker

    monkeypatch.setenv("WORLD_SIZE", "1")
    monkeypatch.setenv("RANK", "0")
    monkeypatch.setenv("LOCAL_RANK", "0")
    monkeypatch.setenv("MASTER_ADDR", "127.0.0.1")
    monkeypatch.setenv("MASTER_PORT", "29500")

    # 1. TrustMOPD calibration + sidecar roundtrip + identity/clock checks
    cfg_trust = OmegaConf.create({"actor": {"checkpoint": {"contents": ["model", "optimizer", "extra", "hf_model"]}}})
    wt = TPUNativeMOPDWorker(config=cfg_trust, role="actor_rollout")
    wt.native = {"version": 1, "teacher_pool": ["/ta", "/tb"], "reference": "/ref"}
    wt.pool_paths = ["/ta", "/tb"]
    wt.opd_config = {"top_k": 32}
    wt.method = get_method("trust_mopd", {"gamma": 7.0, "calibration_batches": 2})
    wt.teacher_updates = {"/ta": 0, "/tb": 0}
    wt.projector = None
    wt.projector_optimizer = None
    wt.prepared = False
    wt._calibration_sum = torch.tensor([4.0, 8.0], dtype=torch.float64)
    wt._calibration_count = torch.tensor(4.0, dtype=torch.float64)

    res = wt.finish_preparation()
    assert res["prepared"] is True
    torch.testing.assert_close(wt.scales, torch.tensor([1.0, 2.0]))
    wt.teacher_updates["/ta"] = 2
    sidecar = tmp_path / "trust_state.pt"
    wt.save_method_state(str(sidecar))

    wt2 = TPUNativeMOPDWorker(config=cfg_trust, role="actor_rollout")
    wt2.native = wt.native
    wt2.pool_paths = list(wt.pool_paths)
    wt2.opd_config = {"top_k": 32}
    wt2.method = get_method("trust_mopd", {"gamma": 7.0, "calibration_batches": 2})
    wt2.teacher_updates = {"/ta": 0, "/tb": 0}
    wt2.projector = None
    wt2.projector_optimizer = None
    wt2.prepared = False
    wt2.load_method_state(str(sidecar), {"/ta": 2, "/tb": 0})
    assert wt2.prepared is True
    torch.testing.assert_close(wt2.scales, torch.tensor([1.0, 2.0]))
    with pytest.raises(ValueError, match="clocks"):
        wt2.load_method_state(str(sidecar), {"/ta": 0, "/tb": 0})

    # 2. Cross-family Latent-MOPD ridge initialization + projector optimizer sidecar roundtrip
    wl = TPUNativeMOPDWorker(config=cfg_trust, role="actor_rollout")
    wl.native = {"version": 1, "teacher_pool": ["/ta", "/tb"], "reference": None}
    wl.pool_paths = ["/ta", "/tb"]
    wl.opd_config = {"top_k": 32}
    wl.method = get_method("latent_mopd", {"regime": "cross_family"})
    wl.teacher_updates = {"/ta": 0, "/tb": 0}
    wl.scales = None
    wl.projector = torch.nn.Linear(3, 5, bias=False)
    wl.projector_optimizer = torch.optim.AdamW(wl.projector.parameters(), lr=1e-2)
    wl.prepared = False
    s_mat = torch.randn(16, 3, dtype=torch.float64)
    t_mat = torch.randn(16, 5, dtype=torch.float64)
    wl._ridge_xx = s_mat.T @ s_mat
    wl._ridge_xy = s_mat.T @ t_mat
    expected_w = torch.linalg.solve(wl._ridge_xx + 1e-3 * 3 * torch.eye(3, dtype=torch.float64), wl._ridge_xy).T.float()
    wl.finish_preparation()
    torch.testing.assert_close(wl.projector.weight, expected_w)

    (wl.projector.weight ** 2).sum().backward()
    wl.projector_optimizer.step()
    wl.projector_optimizer.zero_grad(set_to_none=True)
    wl.teacher_updates["/ta"] = 1
    p_sidecar = tmp_path / "latent_state.pt"
    wl.save_method_state(str(p_sidecar))

    wl2 = TPUNativeMOPDWorker(config=cfg_trust, role="actor_rollout")
    wl2.native = wl.native
    wl2.pool_paths = list(wl.pool_paths)
    wl2.opd_config = {"top_k": 32}
    wl2.method = get_method("latent_mopd", {"regime": "cross_family"})
    wl2.teacher_updates = {"/ta": 0, "/tb": 0}
    wl2.scales = None
    wl2.projector = torch.nn.Linear(3, 5, bias=False)
    wl2.projector_optimizer = torch.optim.AdamW(wl2.projector.parameters(), lr=1e-2)
    wl2.prepared = False
    wl2.load_method_state(str(p_sidecar), {"/ta": 1, "/tb": 0})
    torch.testing.assert_close(wl2.projector.weight, wl.projector.weight)
    assert wl2.projector_optimizer.state[wl2.projector.weight]["step"] == 1


def test_mountinfo_subpath_auto_resolution_without_env_override(tmp_path: Path, monkeypatch):
    from examples.search.retriever import retrieval_server as server

    monkeypatch.delenv("OPD_GCSFUSE_ROOT", raising=False)
    mounts = tmp_path / "mounts"
    mountinfo = tmp_path / "mountinfo"
    vol = tmp_path / "cluster_vol/team/train"
    idx_file = vol / "data/e5.index"
    idx_file.parent.mkdir(parents=True)
    idx_file.write_bytes(b"x")

    mounts.write_text(f"prod-bkt {vol} fuse rw 0 0\n")
    mountinfo.write_text(f"7059 7044 0:848 /team/train {vol} rw,relatime - fuse prod-bkt rw\n")

    assert _gcs_location(vol / "ckpt/a.pt", mounts, mountinfo) == ("prod-bkt", "team/train/ckpt/a.pt")
    assert _gcs_blob_location(vol / "m/model.safetensors", mounts, mountinfo) == (
        "prod-bkt",
        "team/train/m/model.safetensors",
    )

    orig_stat = Path.stat
    monkeypatch.setattr(
        Path,
        "stat",
        lambda self, *a, **kw: SimpleNamespace(st_size=5 * 1024**3) if self == idx_file else orig_stat(self, *a, **kw),
    )
    assert server._gcs_index_location(idx_file, mounts, mountinfo) == ("prod-bkt", "team/train/data/e5.index")


def test_sort_dataproto_by_seq_len_groups_buckets_and_restores_order(tmp_path: Path, monkeypatch):
    from verl import DataProto

    model_src = tmp_path / "src_model"
    model_src.mkdir()
    w = _make_dummy_worker(0, 1, model_src, monkeypatch)
    w.num_local_cores = 2

    prompt_len, resp_len = 16, 4
    eff_lengths = [14, 2, 13, 3, 15, 1]
    attn = torch.zeros((len(eff_lengths), prompt_len + resp_len), dtype=torch.long)
    for i, eff in enumerate(eff_lengths):
        attn[i, prompt_len - eff : prompt_len + 2] = 1
    responses = torch.arange(len(eff_lengths) * resp_len, dtype=torch.long).reshape(len(eff_lengths), resp_len)
    row_ids = torch.arange(len(eff_lengths), dtype=torch.long)
    proto = DataProto.from_dict(tensors={"attention_mask": attn, "responses": responses, "row_ids": row_ids})

    sorted_proto, inv_perm = w._sort_dataproto_by_seq_len(proto)
    assert sorted_proto.batch["row_ids"].tolist() == [5, 1, 3, 2, 0, 4]
    restored = sorted_proto.batch["responses"][inv_perm]
    torch.testing.assert_close(restored, responses)


def test_unified_param_sharding_and_bf16_grad_host_cast(tmp_path: Path, monkeypatch):
    import sys

    model_src = tmp_path / "src_model"
    model_src.mkdir()
    w = _make_dummy_worker(0, 1, model_src, monkeypatch)

    try:
        import jax  # noqa: F401
        import jax.numpy as jnp
        from jax.sharding import NamedSharding, PartitionSpec as P
        has_real_jax = True
    except ImportError:
        has_real_jax = False

    if not has_real_jax:
        class _FakePartitionSpec(tuple):
            def __new__(cls, *axes):
                return super().__new__(cls, axes)

        class _FakeNamedSharding:
            def __init__(self, mesh, spec):
                self.mesh = mesh
                self.spec = spec

            def __eq__(self, other):
                return isinstance(other, _FakeNamedSharding) and self.mesh == other.mesh and self.spec == other.spec

        fake_jnp = SimpleNamespace(bfloat16="bfloat16")
        fake_sharding = SimpleNamespace(NamedSharding=_FakeNamedSharding, PartitionSpec=_FakePartitionSpec)
        fake_jax = SimpleNamespace(numpy=fake_jnp, sharding=fake_sharding)
        monkeypatch.setitem(sys.modules, "jax", fake_jax)
        monkeypatch.setitem(sys.modules, "jax.numpy", fake_jnp)
        monkeypatch.setitem(sys.modules, "jax.sharding", fake_sharding)
        P = _FakePartitionSpec
        NamedSharding = _FakeNamedSharding

        w.mesh = "fake_mesh_4"
        w.rep_sharding = NamedSharding(w.mesh, P())
        w.num_local_cores = 4
        assert w._param_sharding((4096, 2048)) == NamedSharding(w.mesh, P("dp", None))
        assert w._param_sharding((248320,)) == NamedSharding(w.mesh, P("dp"))
        assert w._param_sharding((6, 4)) == w.rep_sharding
        assert w._param_sharding(()) == w.rep_sharding
        w.num_local_cores = 1
        assert w._param_sharding((4096, 2048)) == w.rep_sharding
    else:
        devs = jax.local_devices()
        w.mesh = jax.sharding.Mesh(np.array(devs), ("dp",))
        w.rep_sharding = NamedSharding(w.mesh, P())
        w.num_local_cores = len(devs)
        expected = NamedSharding(w.mesh, P("dp", None)) if len(devs) > 1 else w.rep_sharding
        assert w._param_sharding((4 * max(1, len(devs)), 8)) == expected
        assert w._param_sharding((3, 8)) == w.rep_sharding
        assert w._param_sharding(()) == w.rep_sharding

        bf16_src = jnp.asarray(np.array([[1.5, -2.25], [0.0, 3.0]], dtype=np.float32), dtype=jnp.bfloat16)
        out_f32 = w._jax_grad_to_f32_np(bf16_src)
        assert out_f32.dtype == np.float32 and out_f32.flags.writeable
        np.testing.assert_allclose(out_f32, np.array([[1.5, -2.25], [0.0, 3.0]], dtype=np.float32), rtol=1e-2)

    f32_src = np.array([1.25, -3.5], dtype=np.float32)
    out_plain = w._jax_grad_to_f32_np(f32_src)
    assert out_plain.dtype == np.float32 and out_plain.flags.writeable and out_plain is not f32_src
    np.testing.assert_array_equal(out_plain, f32_src)


def test_cleanup_orphan_stage_dirs_reclaims_dead_pids_and_preserves_live_pid(tmp_path: Path):
    live_sync = tmp_path / f"mopd_vllm_sync_{os.getpid()}"
    dead_sync = tmp_path / "mopd_vllm_sync_999999991"
    dead_teacher = tmp_path / "mopd_teacher_stage_999999992"
    unrelated = tmp_path / "other_dir"
    for d in (live_sync, dead_sync, dead_teacher, unrelated):
        d.mkdir()
        (d / "model.safetensors").write_bytes(b"data")

    removed = _cleanup_orphan_stage_dirs(tmp_path)
    assert removed == 2
    assert live_sync.is_dir()
    assert unrelated.is_dir()
    assert not dead_sync.exists()
    assert not dead_teacher.exists()


def test_unified_libtpu_hbm_limit_buffer_cleanup_and_oom_self_heal(tmp_path: Path, monkeypatch):
    model_src = tmp_path / "src_model"
    model_src.mkdir()
    w = _make_dummy_worker(0, 1, model_src, monkeypatch)

    # 1. Default ('auto') leaves LIBTPU_INIT_ARGS untouched on unknown / <80 GiB TPUs (v4/v5e/v6e),
    #    automatically caps at 58000 MiB on 95 GiB/core TPUs (v5p/v7x), and honors explicit overrides.
    empty_pci = tmp_path / "pci_empty"
    empty_pci.mkdir()
    monkeypatch.delenv("LIBTPU_INIT_ARGS", raising=False)
    monkeypatch.delenv("OPD_TPU_MAX_HBM_MIB", raising=False)
    monkeypatch.delenv("TPU_ACCELERATOR_TYPE", raising=False)
    monkeypatch.delenv("ACCELERATOR_TYPE", raising=False)
    monkeypatch.delenv("TPU_TYPE", raising=False)
    w._configure_libtpu_hbm_limit(pci_root=empty_pci)
    assert "LIBTPU_INIT_ARGS" not in os.environ

    # v6e (0x1ae0:0x006f, 32 GiB) stays uncapped in auto mode
    v6e_pci = tmp_path / "pci_v6e"
    (v6e_pci / "0000:00:04.0").mkdir(parents=True)
    (v6e_pci / "0000:00:04.0" / "vendor").write_text("0x1ae0\n")
    (v6e_pci / "0000:00:04.0" / "device").write_text("0x006f\n")
    assert _detect_auto_tpu_max_hbm_mib(pci_root=v6e_pci) is None
    w._configure_libtpu_hbm_limit(pci_root=v6e_pci)
    assert "LIBTPU_INIT_ARGS" not in os.environ

    # TPU7x (0x1ae0:0x0076, 95 GiB/core) and v5p (0x1ae0:0x0062, 95 GiB/core) auto-cap to 58000 MiB
    v7x_pci = tmp_path / "pci_v7x"
    (v7x_pci / "0000:00:04.0").mkdir(parents=True)
    (v7x_pci / "0000:00:04.0" / "vendor").write_text("0x1ae0\n")
    (v7x_pci / "0000:00:04.0" / "device").write_text("0x0076\n")
    assert _detect_auto_tpu_max_hbm_mib(pci_root=v7x_pci) == 58000
    w._configure_libtpu_hbm_limit(pci_root=v7x_pci)
    assert os.environ["LIBTPU_INIT_ARGS"] == "--xla_tpu_max_hbm_size_mib=58000"

    # OPD_TPU_MAX_HBM_MIB=off disables auto-capping even on TPU7x
    monkeypatch.delenv("LIBTPU_INIT_ARGS", raising=False)
    monkeypatch.setenv("OPD_TPU_MAX_HBM_MIB", "off")
    w._configure_libtpu_hbm_limit(pci_root=v7x_pci)
    assert "LIBTPU_INIT_ARGS" not in os.environ

    # Explicit positive value overrides auto detection
    monkeypatch.setenv("OPD_TPU_MAX_HBM_MIB", "44000")
    w._configure_libtpu_hbm_limit(pci_root=v6e_pci)
    assert os.environ["LIBTPU_INIT_ARGS"] == "--xla_tpu_max_hbm_size_mib=44000"

    # Existing flag is preserved without duplication
    w._configure_libtpu_hbm_limit(pci_root=v7x_pci)
    assert os.environ["LIBTPU_INIT_ARGS"] == "--xla_tpu_max_hbm_size_mib=44000"

    # Tmpfs mount detection distinguishes dedicated /tmp/tpu_logs tmpfs from rootfs '/'
    mounts_f = tmp_path / "proc_mounts"
    mounts_f.write_text(
        "overlay / overlay rw 0 0\n"
        "tmpfs /tmp/tpu_logs tmpfs rw,size=134217728k 0 0\n"
    )
    assert _is_tmpfs_mount(Path("/tmp/tpu_logs"), mounts_f) is True
    assert _is_tmpfs_mount(Path("/tmp/other_folder"), mounts_f) is False

    # Evaluation-only workers leave LIBTPU_INIT_ARGS untouched
    monkeypatch.delenv("LIBTPU_INIT_ARGS", raising=False)
    w_eval = _make_dummy_worker(0, 1, model_src, monkeypatch)
    w_eval.config = OmegaConf.create({"opd": {"evaluation_only": True}})
    w_eval._configure_libtpu_hbm_limit()
    assert "LIBTPU_INIT_ARGS" not in os.environ

    # 2. _delete_jax_arrays frees unprotected buffers and preserves protected live student/vLLM buffers
    class _FakeBuf:
        def __init__(self):
            self.deleted = False

        def is_deleted(self):
            return self.deleted

        def delete(self):
            self.deleted = True

    live_student = _FakeBuf()
    init_vllm = _FakeBuf()
    stale_prev = _FakeBuf()
    w._student_params_jax = {"w": live_student}
    w._student_buffers_jax = {}
    w._init_vllm_array_ids = frozenset({id(init_vllm)})
    w._delete_jax_arrays({"a": live_student, "b": init_vllm, "c": stale_prev}, w._protected_array_ids())
    assert stale_prev.deleted is True
    assert live_student.deleted is False
    assert init_vllm.deleted is False

    # 3. _lru_store retains 16 compiled buckets by default across 6 domains
    monkeypatch.delenv("OPD_MAX_COMPILED_BUCKETS", raising=False)
    cache: dict[int, object] = {}
    for idx in range(16):
        w._lru_store(cache, idx, object())
    assert len(cache) == 16
    w._lru_store(cache, 16, object())
    assert len(cache) == 16 and 0 not in cache and 16 in cache

    # 4. _call_with_hbm_oom_retry flushes JIT caches and retries once on RESOURCE_EXHAUSTED
    cleared_calls = []
    fn_cached = SimpleNamespace(clear_cache=lambda: cleared_calls.append("cleared"))
    w._compiled_scorers = {("b",): fn_cached}
    w._compiled_grad_fns = {("g",): fn_cached}
    attempts = {"n": 0}

    def _flaky():
        attempts["n"] += 1
        if attempts["n"] == 1:
            raise RuntimeError("RESOURCE_EXHAUSTED: E0101: RuntimeProgramAllocationFailure")
        return "ok"

    assert w._call_with_hbm_oom_retry(_flaky) == "ok"
    assert attempts["n"] == 2
    assert len(cleared_calls) == 2
    assert not w._compiled_scorers and not w._compiled_grad_fns
