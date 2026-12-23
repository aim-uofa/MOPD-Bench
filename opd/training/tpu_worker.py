"""8-chip / 16-core TPU training, rollout and validation worker for MOPD-Bench.

Each TPU host runs one TPUOPDWorker owning all local TPU cores (8 logical TensorCores
across 4 dual-core TPU v7x chips per host = 16 logical cores / 8 physical chips across
2 hosts):
  * Rollout & held-out validation use an in-process vllm-tpu engine sharded across all
    local TPU cores (TP=8 per host), synchronized live via VllmModelWrapper.load_weights
    + refresh_model_state_leaves without XLA recompilation.
  * Student & frozen-teacher scoring and student gradient computation run via compiled
    8-way data-parallel JAX/torchax functions across all local TPU cores on every host.
  * Cross-host gradient and metric reductions use a dedicated ProcessGroupGloo channel
    so vLLM's internal distributed state is never disturbed.
  * Master weights, gradient clipping, AdamW and LR scheduling run in exact FP32 on CPU.
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack, closing, contextmanager
from copy import deepcopy
from dataclasses import fields
from datetime import timedelta
import gc
import io
import json
import os
from pathlib import Path
import random
import resource
import shutil
import time
from typing import Any

import numpy as np
from omegaconf import DictConfig, OmegaConf
from tensordict import TensorDict
import torch
from torch.distributed import ReduceOp, TCPStore
from torch.distributed.distributed_c10d import AllreduceOptions, ProcessGroupGloo

from verl import DataProto
from verl.single_controller.base import Worker
from verl.single_controller.base.decorator import Dispatch, register
from verl.utils import hf_processor, hf_tokenizer
from verl.utils.model import get_generation_config
from verl.utils.torch_functional import (
    get_constant_schedule_with_warmup,
    get_cosine_schedule_with_warmup,
    get_response_mask,
    pad_2d_list_to_length,
)

from opd.methods import DistillationBatch, get_method, load_method_plugin
from opd.scoring import extract_features, extract_student_features, response_logits, validate_tokenizers
from opd.training.native_mopd import NATIVE_METHODS, POOL_METHODS


def _prompt_bucket(prompt_len: int) -> int:
    """Round prompt width up to a power-of-two bucket (>= 64) to bound XLA compilations."""
    b = 64
    while b < prompt_len:
        b *= 2
    return b


def _is_tmpfs_mount(target_dir: Path, mounts_path: Path = Path("/proc/mounts")) -> bool:
    """Return True when target_dir itself is backed by a dedicated tmpfs mount."""
    if not mounts_path.is_file():
        return False
    resolved = Path(os.path.abspath(str(target_dir)))
    best: tuple[Path, str] | None = None
    try:
        for line in mounts_path.read_text().splitlines():
            parts = line.split()
            if len(parts) >= 3:
                mp, fstype = Path(parts[1]), parts[2]
                if resolved.is_relative_to(mp) and (best is None or mp.is_relative_to(best[0])):
                    best = (mp, fstype)
    except OSError:
        return False
    return bool(best is not None and best[0] != Path("/") and best[1] == "tmpfs")


def _local_stage_base(mounts_path: Path = Path("/proc/mounts")) -> Path:
    """Return fast local staging directory (prefers OPD_STAGE_DIR, then >=32 GiB tmpfs mounts, over TMPDIR)."""
    explicit = os.environ.get("OPD_STAGE_DIR", "").strip()
    if explicit:
        return Path(explicit)
    min_free = 32 * (1024**3)
    tpu_logs = Path("/tmp/tpu_logs")
    try:
        if tpu_logs.is_dir() and _is_tmpfs_mount(tpu_logs, mounts_path) and shutil.disk_usage(tpu_logs).free >= min_free:
            return tpu_logs / "mopd-stage"
    except OSError:
        pass
    shm = Path("/dev/shm")
    try:
        if shm.is_dir() and shutil.disk_usage(shm).free >= min_free:
            return shm / "mopd-stage"
    except OSError:
        pass
    tmpdir = os.environ.get("TMPDIR", "").strip()
    return Path(tmpdir) if tmpdir else Path("/tmp")


# Google PCI Vendor ID (0x1ae0) device IDs by per-core HBM tier:
#   - >= 80 GiB/core (95 GiB/core): 0x0062 (TPU v5p), 0x0075 / 0x0076 (TPU7x / Ironwood)
#   - <  80 GiB/core: 0x0027 (Edge), 0x0056 (v2/v3), 0x005e (v4), 0x0063 (v5e), 0x006f (v6e)
_HIGH_HBM_TPU_PCI_DEVICES = frozenset({0x0062, 0x0075, 0x0076})
_LOW_HBM_TPU_PCI_DEVICES = frozenset({0x0027, 0x0056, 0x005E, 0x0063, 0x006F})
_DEFAULT_HIGH_HBM_CAP_MIB = 58000


def _detect_auto_tpu_max_hbm_mib(pci_root: Path = Path("/sys/bus/pci/devices")) -> int | None:
    """Passively detect 95 GiB/core TPUs (v5p / v7x) before libtpu initializes and return 58000 MiB cap.

    Reads only sysfs PCI identifiers and accelerator env hints (zero libtpu/VFIO initialization),
    leaving 16-32 GiB/core TPUs (v4 / v5e / v6e) uncapped.
    """
    if pci_root.is_dir():
        saw_low = False
        try:
            for dev_dir in pci_root.iterdir():
                vendor_f = dev_dir / "vendor"
                device_f = dev_dir / "device"
                if not (vendor_f.is_file() and device_f.is_file()):
                    continue
                if vendor_f.read_text().strip().lower() != "0x1ae0":
                    continue
                dev_id = int(device_f.read_text().strip(), 16)
                if dev_id in _HIGH_HBM_TPU_PCI_DEVICES:
                    return _DEFAULT_HIGH_HBM_CAP_MIB
                if dev_id in _LOW_HBM_TPU_PCI_DEVICES:
                    saw_low = True
        except (OSError, ValueError):
            pass
        if saw_low:
            return None

    for env_key in ("TPU_ACCELERATOR_TYPE", "ACCELERATOR_TYPE", "TPU_TYPE"):
        hint = os.environ.get(env_key, "").strip().lower()
        if not hint:
            continue
        if any(tag in hint for tag in ("v5p", "v7", "tpu7")):
            return _DEFAULT_HIGH_HBM_CAP_MIB
        if any(tag in hint for tag in ("v2", "v3", "v4", "v5e", "v5lite", "v6e")):
            return None
    return None


def _pid_is_alive(pid: int) -> bool:
    if pid <= 0:
        return False
    if pid == os.getpid():
        return True
    try:
        os.kill(pid, 0)
        return True
    except ProcessLookupError:
        return False
    except PermissionError:
        return True


def _cleanup_orphan_stage_dirs(*roots: Path) -> int:
    """Remove orphaned mopd_vllm_sync_<pid> / mopd_teacher_stage_<pid> directories left by dead workers."""
    removed = 0
    seen: set[Path] = set()
    for root in roots:
        if not root.is_dir():
            continue
        rp = root.resolve()
        if rp in seen:
            continue
        seen.add(rp)
        for prefix in ("mopd_vllm_sync_", "mopd_teacher_stage_"):
            for entry in root.glob(f"{prefix}*"):
                if not entry.is_dir():
                    continue
                suffix = entry.name[len(prefix) :]
                if suffix.isdigit() and not _pid_is_alive(int(suffix)):
                    shutil.rmtree(entry, ignore_errors=True)
                    removed += 1
    return removed


def _gcs_location(
    target_path: Path,
    mounts_path: Path = Path("/proc/mounts"),
    mountinfo_path: Path | None = None,
) -> tuple[str, str] | None:
    """Resolve (bucket_name, object_key) when target_path resides on a Linux gcsfuse mount."""
    src = Path(os.path.abspath(str(target_path)))
    root_override = os.environ.get("OPD_GCSFUSE_ROOT", "").strip()
    mi = mountinfo_path if mountinfo_path is not None else (Path("/proc/self/mountinfo") if mounts_path == Path("/proc/mounts") else None)
    if not root_override and mi is not None and mi.is_file():
        best = None
        for line in mi.read_text().splitlines():
            if " - " not in line:
                continue
            lhs, rhs = line.split(" - ", 1)
            lp, rp = lhs.split(), rhs.split()
            if len(lp) >= 5 and len(rp) >= 2:
                fs_root, mp = lp[3], Path(lp[4])
                fstype, source = rp[0], rp[1]
                if src.is_relative_to(mp) and (best is None or mp.is_relative_to(best[0])):
                    best = (mp, source, fstype, fs_root)
        if best and best[2] in {"fuse", "fuse.gcsfuse"}:
            sub = Path(best[3].lstrip("/"))
            rel = src.relative_to(best[0])
            return best[1], (sub / rel).as_posix() if str(sub) not in ("", ".") else rel.as_posix()
    if not mounts_path.is_file():
        return None
    mount = None
    for line in mounts_path.read_text().splitlines():
        parts = line.split()
        if len(parts) >= 3:
            source, mountpoint, fstype = parts[0], Path(parts[1]), parts[2]
            if src.is_relative_to(mountpoint) and (mount is None or mountpoint.is_relative_to(mount[0])):
                mount = (mountpoint, source, fstype)
    if not (mount and mount[2] in {"fuse", "fuse.gcsfuse"}):
        return None
    root_override = os.environ.get("OPD_GCSFUSE_ROOT", "").strip()
    bucket_root = (
        Path(os.path.abspath(root_override))
        if root_override and src.is_relative_to(Path(os.path.abspath(root_override)))
        else mount[0]
    )
    return mount[1], src.relative_to(bucket_root).as_posix()


def _save_large_file_zero_fuse(writer_fn, target_path: Path, *, bytes_fn=None) -> None:
    """Serialize a multi-GB checkpoint file in CPU RAM (io.BytesIO) and stream directly to GCS (0 B /tmp & 0 B gcsfuse)."""
    loc = _gcs_location(target_path)
    if loc is None:
        writer_fn(target_path)
        return
    bucket_name, object_key = loc
    buf: io.BytesIO | None = None
    try:
        if bytes_fn is not None:
            raw_bytes = bytes_fn()
            nbytes = len(raw_bytes)
            buf = io.BytesIO(raw_bytes)
            del raw_bytes
        else:
            buf = io.BytesIO()
            writer_fn(buf)
            nbytes = buf.getbuffer().nbytes
            buf.seek(0)
        from google.cloud import storage

        with closing(storage.Client()) as client:
            blob = client.bucket(bucket_name).blob(object_key)
            blob.chunk_size = 64 * 1024 * 1024
            blob.upload_from_file(buf, size=nbytes, timeout=600)
    except Exception as exc:
        print(f"[TPUOPDWorker] In-memory GCS upload fallback for {target_path} ({exc})", flush=True)
        writer_fn(target_path)
    finally:
        if buf is not None:
            buf.close()
            del buf
        gc.collect()


def _torch_load_zero_fuse(src_path: Path) -> Any:
    """Stream a multi-GB checkpoint shard from GCS directly into CPU RAM and torch.load (0 B /tmp & 0 B gcsfuse)."""
    loc = _gcs_location(src_path)
    if loc is None:
        return torch.load(src_path, weights_only=False, map_location="cpu")
    bucket_name, object_key = loc
    raw_buf: bytearray | bytes | None = None
    try:
        from google.cloud import storage
        from requests.adapters import HTTPAdapter

        chunk_size = 64 * 1024 * 1024
        with closing(storage.Client()) as client:
            client._http.mount("https://", HTTPAdapter(pool_connections=32, pool_maxsize=32))
            blob = client.bucket(bucket_name).get_blob(object_key)
            if blob is None:
                raise FileNotFoundError(f"gs://{bucket_name}/{object_key}")
            if blob.size <= chunk_size:
                raw_buf = blob.download_as_bytes(raw_download=True, if_generation_match=blob.generation, timeout=180)
            else:
                raw_buf = bytearray(blob.size)
                mv = memoryview(raw_buf)

                def fetch_range(start: int):
                    stop = min(start + chunk_size, blob.size)
                    data = blob.download_as_bytes(
                        start=start, end=stop - 1, raw_download=True, if_generation_match=blob.generation, timeout=180
                    )
                    if len(data) != stop - start:
                        raise IOError(f"Incomplete range [{start}, {stop}) for {object_key}")
                    mv[start:stop] = data

                try:
                    with ThreadPoolExecutor(max_workers=16) as pool:
                        list(pool.map(fetch_range, range(0, blob.size, chunk_size)))
                finally:
                    mv.release()
        with io.BytesIO(raw_buf) as bio:
            return torch.load(bio, weights_only=False, map_location="cpu")
    except Exception as exc:
        print(f"[TPUOPDWorker] Direct GCS RAM load fallback for {src_path} ({exc})", flush=True)
        return torch.load(src_path, weights_only=False, map_location="cpu")
    finally:
        del raw_buf
        gc.collect()


def _stage_checkpoint_from_gcs(src_path: str, dest_dir: Path) -> str:
    """Stream a gcsfuse-mounted checkpoint directly from GCS into dest_dir to keep gcsfuse cache at 0 B."""
    src = Path(src_path).resolve()
    loc = _gcs_location(src)
    if loc is None:
        return str(src)

    bucket_name, rel_prefix = loc
    prefix = rel_prefix.rstrip("/") + "/"
    try:
        from google.cloud import storage
        from requests.adapters import HTTPAdapter

        if dest_dir.exists():
            shutil.rmtree(dest_dir)
        dest_dir.mkdir(parents=True, exist_ok=True)
        chunk_size = 64 * 1024 * 1024
        with closing(storage.Client()) as client, ExitStack() as files:
            client._http.mount("https://", HTTPAdapter(pool_connections=32, pool_maxsize=32))
            blobs = [b for b in client.list_blobs(client.bucket(bucket_name), prefix=prefix) if not b.name.endswith("/")]
            if not blobs:
                raise FileNotFoundError(f"No GCS blobs under gs://{bucket_name}/{prefix}")
            tasks = []
            for blob in blobs:
                rel = blob.name[len(prefix) :]
                if not rel:
                    continue
                if Path(rel).is_absolute() or ".." in Path(rel).parts:
                    raise ValueError(f"Invalid checkpoint object path: {rel!r}")
                target = dest_dir / rel
                target.parent.mkdir(parents=True, exist_ok=True)
                if blob.size == 0:
                    target.write_bytes(b"")
                elif blob.size <= chunk_size:
                    tasks.append(("whole", blob, target, 0, blob.size))
                else:
                    fd = os.open(str(target), os.O_CREAT | os.O_WRONLY | os.O_TRUNC, 0o644)
                    files.callback(os.close, fd)
                    os.truncate(fd, blob.size)
                    for start in range(0, blob.size, chunk_size):
                        stop = min(start + chunk_size, blob.size)
                        tasks.append(("range", blob, fd, start, stop))

            def fetch(item):
                kind, blob, dst, start, stop = item
                if kind == "whole":
                    data = blob.download_as_bytes(raw_download=True, if_generation_match=blob.generation, timeout=180)
                    if len(data) != stop:
                        raise IOError(f"Size mismatch for {blob.name}")
                    dst.write_bytes(data)
                else:
                    data = blob.download_as_bytes(
                        start=start, end=stop - 1, raw_download=True, if_generation_match=blob.generation, timeout=180
                    )
                    if len(data) != stop - start:
                        raise IOError(f"Range mismatch for {blob.name}")
                    written = 0
                    mv = memoryview(data)
                    while written < len(mv):
                        written += os.pwrite(dst, mv[written:], start + written)

            with ThreadPoolExecutor(max_workers=16) as pool:
                list(pool.map(fetch, tasks))
        return str(dest_dir)
    except Exception as exc:
        print(f"[TPUOPDWorker] GCS direct stage fallback to {src} ({exc})", flush=True)
        if dest_dir.exists():
            shutil.rmtree(dest_dir, ignore_errors=True)
        return str(src)


def _load_hf_model_cpu(model_path: str, dtype: torch.dtype = torch.float32) -> tuple[torch.nn.Module, dict[str, torch.dtype]]:
    """Load HF causal/conditional-generation model on CPU with eager attention for torchax."""
    from safetensors import safe_open
    from transformers import AutoConfig, AutoModelForCausalLM

    try:
        from transformers import AutoModelForVision2Seq
    except ImportError:
        from transformers import AutoModelForImageTextToText as AutoModelForVision2Seq

    cfg = AutoConfig.from_pretrained(model_path, attn_implementation="eager")
    cfg._attn_implementation = "eager"
    if hasattr(cfg, "text_config") and cfg.text_config is not None:
        cfg.text_config._attn_implementation = "eager"

    if getattr(cfg, "model_type", None) == "qwen3_5":
        from transformers import Qwen3_5ForConditionalGeneration
        model_cls = Qwen3_5ForConditionalGeneration
    elif type(cfg) in AutoModelForVision2Seq._model_mapping.keys():
        model_cls = AutoModelForVision2Seq
    else:
        model_cls = AutoModelForCausalLM

    # Record original checkpoint dtypes so HF exports preserve FP32 recurrent params.
    orig_dtypes: dict[str, torch.dtype] = {}
    p = Path(model_path)
    idx_file = p / "model.safetensors.index.json"
    shard_files = (
        sorted(set(json.loads(idx_file.read_text())["weight_map"].values()))
        if idx_file.is_file()
        else (["model.safetensors"] if (p / "model.safetensors").is_file() else [])
    )
    str_to_dtype = {
        "BF16": torch.bfloat16,
        "F16": torch.float16,
        "F32": torch.float32,
        "F64": torch.float64,
    }
    for sf in shard_files:
        sf_path = p / sf
        if sf_path.is_file():
            with safe_open(str(sf_path), framework="pt", device="cpu") as f:
                for k in f.keys():
                    dt_str = f.get_slice(k).get_dtype()
                    if dt_str in str_to_dtype:
                        orig_dtypes[k] = str_to_dtype[dt_str]

    model = model_cls.from_pretrained(model_path, config=cfg, torch_dtype=dtype)
    model.eval()
    _install_tpu_gated_delta_scan_patch(model)
    return model, orig_dtypes


def _install_tpu_gated_delta_scan_patch(model: torch.nn.Module) -> None:
    """Install O(1)-graph JAX scan + @jax.checkpoint rematerialization across Qwen3.5 layers under torchax.

    Keeps full-scale 8k..32k backward temporary HBM under ~20 GiB/core on both Qwen3.5-2B and Qwen3.5-4B:
      1. 512-token @jax.checkpoint macro-scan over 64-token GatedDeltaNet chunks (avoids 10+ GiB FP32 pre-scan buffers).
      2. 512-token @jax.checkpoint shift-multiply-add causal depthwise conv1d (avoids XLA F.conv1d groups=8192 20+ GiB expansion).
      3. 2D causal mask + 128-query @jax.checkpoint scan eager attention (avoids [1, 16, S, S] 64 GiB attention matrices).
      4. @jax.checkpoint scan over 512-token Linear/MLP/RMSNormGated blocks + per-DecoderLayer @jax.checkpoint.
    """
    try:
        from transformers.models.qwen3_5 import modeling_qwen3_5 as q35_mod
    except ImportError:
        return

    import torch.nn.functional as F
    from opd.methods.base import _is_concrete_tensor

    if not getattr(q35_mod, "_mopd_tpu_orig_saved", False):
        q35_mod._mopd_orig_delta_fn = getattr(q35_mod, "torch_chunk_gated_delta_rule", None)
        q35_mod._mopd_orig_conv1d_fn = getattr(q35_mod, "causal_conv1d_fn", None)
        q35_mod._mopd_orig_eager_attn = getattr(q35_mod, "eager_attention_forward", None)
        q35_mod._mopd_orig_create_causal = getattr(q35_mod, "create_causal_mask", None)
        q35_mod._mopd_tpu_orig_saved = True

    orig_delta_fn = q35_mod._mopd_orig_delta_fn
    orig_conv1d_fn = q35_mod._mopd_orig_conv1d_fn
    orig_eager_attn = q35_mod._mopd_orig_eager_attn
    orig_create_causal = q35_mod._mopd_orig_create_causal
    l2norm_fn = getattr(q35_mod, "l2norm", None)
    repeat_kv = getattr(q35_mod, "repeat_kv", None)
    if orig_delta_fn is None:
        return

    scan_blk = 256
    norm_blk = 4096

    def _single_block_gated_delta(
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        g: torch.Tensor,
        beta: torch.Tensor,
        chunk_size: int = 64,
        initial_state: torch.Tensor | None = None,
        output_final_state: bool = False,
        use_qk_l2norm_in_kernel: bool = False,
        **kwargs,
    ):
        import jax
        import jax.numpy as jnp
        from torchax.interop import jax_view, torch_view

        initial_dtype = query.dtype
        batch_size, sequence_length, _, k_head_dim = key.shape
        num_v_heads, v_head_dim = value.shape[-2:]
        recurrent_state_shape = (batch_size, num_v_heads, k_head_dim, v_head_dim)
        padded_output_shape = (batch_size, num_v_heads, -1, v_head_dim)
        decay = g

        query, key, value, beta, decay = [
            x.transpose(1, 2).to(torch.float32, memory_format=torch.contiguous_format)
            for x in (query, key, value, beta, decay)
        ]
        if use_qk_l2norm_in_kernel and l2norm_fn is not None:
            query = l2norm_fn(query, dim=-1, eps=1e-6)
            key = l2norm_fn(key, dim=-1, eps=1e-6)
        query = query * (query.shape[-1] ** -0.5)

        pad_size = (chunk_size - sequence_length % chunk_size) % chunk_size
        if pad_size:
            query, key, value = (F.pad(x, (0, 0, 0, pad_size)) for x in (query, key, value))
            beta, decay = (F.pad(x, (0, pad_size)) for x in (beta, decay))

        v_beta = value * beta.unsqueeze(-1)
        k_beta = key * beta.unsqueeze(-1)
        query, key, k_beta, v_beta = [
            x.reshape(x.shape[0], x.shape[1], -1, chunk_size, x.shape[-1])
            for x in (query, key, k_beta, v_beta)
        ]
        decay = decay.reshape(decay.shape[0], decay.shape[1], -1, chunk_size)

        strictly_upper_mask = torch.ones(chunk_size, chunk_size, dtype=torch.bool, device=query.device).triu(1)
        cum_decay = decay.cumsum(dim=3)
        pairwise_decay = (cum_decay.unsqueeze(4) - cum_decay.unsqueeze(3)).masked_fill(
            strictly_upper_mask, float("-inf")
        ).exp()

        ut_system = (k_beta @ key.transpose(-1, -2)) * pairwise_decay
        intra_chunk_attn = (query @ key.transpose(-1, -2)) * pairwise_decay
        decayed_k_beta = k_beta * cum_decay.exp().unsqueeze(-1)

        new_values = torch.linalg.solve_triangular(ut_system, v_beta, upper=False, unitriangular=True)
        k_cumdecay = torch.linalg.solve_triangular(ut_system, decayed_k_beta, upper=False, unitriangular=True)

        if initial_state is None:
            init_state_t = torch.zeros(recurrent_state_shape, dtype=new_values.dtype, device=new_values.device)
        else:
            init_state_t = initial_state.to(new_values)

        query = query * cum_decay.exp().unsqueeze(-1)
        key = key * (cum_decay[..., -1:] - cum_decay).exp().unsqueeze(-1)
        chunk_decay = cum_decay[..., -1].exp()[..., None, None]

        prec = jax.lax.Precision.HIGHEST
        scan_inputs = tuple(
            jnp.moveaxis(jax_view(t), 2, 0)
            for t in (query, key, k_cumdecay, new_values, intra_chunk_attn, chunk_decay)
        )

        def _scan_body(state_j, step_xs):
            q_i, k_i, kc_i, nv_i, intra_i, cd_i = step_xs
            v_new = nv_i - jnp.matmul(kc_i, state_j, precision=prec)
            inter_attn = jnp.matmul(q_i, state_j, precision=prec)
            out_i = inter_attn + jnp.matmul(intra_i, v_new, precision=prec)
            next_state = state_j * cd_i + jnp.matmul(jnp.swapaxes(k_i, -1, -2), v_new, precision=prec)
            return next_state, out_i

        final_state_j, outs_j = jax.lax.scan(_scan_body, jax_view(init_state_t), scan_inputs)
        core_attn_out = torch_view(jnp.moveaxis(outs_j, 0, 2))
        last_recurrent_state = torch_view(final_state_j) if output_final_state else None

        core_attn_out = core_attn_out.reshape(padded_output_shape)[:, :, :sequence_length]
        core_attn_out = core_attn_out.transpose(1, 2).to(initial_dtype, memory_format=torch.contiguous_format)
        return core_attn_out, last_recurrent_state

    def _tpu_scan_chunk_gated_delta_rule(
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        g: torch.Tensor,
        beta: torch.Tensor,
        chunk_size: int = 64,
        initial_state: torch.Tensor | None = None,
        output_final_state: bool = False,
        use_qk_l2norm_in_kernel: bool = False,
        **kwargs,
    ):
        if _is_concrete_tensor(query):
            return orig_delta_fn(
                query, key, value, g, beta,
                chunk_size=chunk_size,
                initial_state=initial_state,
                output_final_state=output_final_state,
                use_qk_l2norm_in_kernel=use_qk_l2norm_in_kernel,
                **kwargs,
            )
        macro_tok = scan_blk
        seq_len = query.shape[1]
        if chunk_size != 64 or seq_len <= macro_tok or seq_len % macro_tok != 0:
            return _single_block_gated_delta(
                query, key, value, g, beta,
                chunk_size=chunk_size,
                initial_state=initial_state,
                output_final_state=output_final_state,
                use_qk_l2norm_in_kernel=use_qk_l2norm_in_kernel,
            )

        import jax
        import jax.numpy as jnp
        from torchax.interop import jax_view, torch_view

        bsz, _, _, dk = key.shape
        hv, dv = value.shape[-2:]
        n_m = seq_len // macro_tok
        init_j = (
            jax_view(initial_state).astype(jnp.float32)
            if initial_state is not None
            else jnp.zeros((bsz, hv, dk, dv), dtype=jnp.float32)
        )
        q_m = jnp.moveaxis(jax_view(query).reshape(bsz, n_m, macro_tok, *query.shape[2:]), 1, 0)
        k_m = jnp.moveaxis(jax_view(key).reshape(bsz, n_m, macro_tok, *key.shape[2:]), 1, 0)
        v_m = jnp.moveaxis(jax_view(value).reshape(bsz, n_m, macro_tok, *value.shape[2:]), 1, 0)
        g_m = jnp.moveaxis(jax_view(g).reshape(bsz, n_m, macro_tok, hv), 1, 0)
        b_m = jnp.moveaxis(jax_view(beta).reshape(bsz, n_m, macro_tok, hv), 1, 0)

        @jax.checkpoint
        def _macro_step(st_j, xs):
            qb, kb, vb, gb, bb = xs
            out_t, next_st_t = _single_block_gated_delta(
                torch_view(qb), torch_view(kb), torch_view(vb),
                torch_view(gb), torch_view(bb),
                chunk_size=64,
                initial_state=torch_view(st_j),
                output_final_state=True,
                use_qk_l2norm_in_kernel=use_qk_l2norm_in_kernel,
            )
            return jax_view(next_st_t).astype(jnp.float32), jax_view(out_t)

        final_st_j, out_blks_j = jax.lax.scan(_macro_step, init_j, (q_m, k_m, v_m, g_m, b_m))
        out_j = jnp.moveaxis(out_blks_j, 0, 1).reshape(bsz, seq_len, hv, dv)
        return torch_view(out_j), (torch_view(final_st_j) if output_final_state else None)

    q35_mod.torch_chunk_gated_delta_rule = _tpu_scan_chunk_gated_delta_rule

    if orig_conv1d_fn is not None:
        def _tpu_shift_causal_conv1d_fn(x, weight, bias=None, activation=None, **kwargs):
            if _is_concrete_tensor(x):
                return orig_conv1d_fn(x, weight, bias=bias, activation=activation, **kwargs)
            import jax
            import jax.numpy as jnp
            from torchax.interop import jax_view, torch_view

            bsz, ch, seq_len = x.shape
            x_j = jnp.swapaxes(jax_view(x), 1, 2)
            w_j = jax_view(weight)
            if w_j.ndim == 3:
                w_j = jnp.squeeze(w_j, axis=1)
            k_sz = w_j.shape[-1]
            b_j = jax_view(bias) if bias is not None else None
            orig_dt = x_j.dtype
            blk = scan_blk

            if seq_len > blk and seq_len % blk == 0:
                n_c = seq_len // blk
                x_blks = jnp.moveaxis(x_j.reshape(bsz, n_c, blk, ch), 1, 0)
                init_prev = jnp.zeros((bsz, k_sz - 1, ch), dtype=orig_dt)

                @jax.checkpoint
                def _conv_step(prev, xb):
                    win = jnp.concatenate([prev, xb], axis=1)
                    acc = jnp.zeros((bsz, blk, ch), dtype=jnp.float32)
                    for k in range(k_sz):
                        acc = acc + win[:, k : k + blk, :].astype(jnp.float32) * w_j[None, None, :, k].astype(jnp.float32)
                    if b_j is not None:
                        acc = acc + b_j[None, None, :].astype(jnp.float32)
                    if activation in ("silu", "swish"):
                        acc = jax.nn.silu(acc)
                    return xb[:, -(k_sz - 1) :, :], acc.astype(orig_dt)

                _, y_blks = jax.lax.scan(_conv_step, init_prev, x_blks)
                y_j = jnp.swapaxes(jnp.moveaxis(y_blks, 0, 1).reshape(bsz, seq_len, ch), 1, 2)
                return torch_view(y_j)

            win = jnp.pad(x_j, ((0, 0), (k_sz - 1, 0), (0, 0)))
            acc = jnp.zeros((bsz, seq_len, ch), dtype=jnp.float32)
            for k in range(k_sz):
                acc = acc + win[:, k : k + seq_len, :].astype(jnp.float32) * w_j[None, None, :, k].astype(jnp.float32)
            if b_j is not None:
                acc = acc + b_j[None, None, :].astype(jnp.float32)
            if activation in ("silu", "swish"):
                acc = jax.nn.silu(acc)
            return torch_view(jnp.swapaxes(acc.astype(orig_dt), 1, 2))

        q35_mod.causal_conv1d_fn = _tpu_shift_causal_conv1d_fn

    if orig_create_causal is not None:
        def _fast_create_causal_mask(config, inputs_embeds, attention_mask, past_key_values, position_ids, **kwargs):
            if _is_concrete_tensor(inputs_embeds):
                return orig_create_causal(
                    config=config, inputs_embeds=inputs_embeds, attention_mask=attention_mask,
                    past_key_values=past_key_values, position_ids=position_ids, **kwargs
                )
            if attention_mask is not None and attention_mask.ndim == 2:
                return attention_mask
            return torch.ones((inputs_embeds.shape[0], inputs_embeds.shape[1]), dtype=torch.int32, device=inputs_embeds.device)

        q35_mod.create_causal_mask = _fast_create_causal_mask

    if orig_eager_attn is not None and repeat_kv is not None:
        def _patched_eager_attention_forward(module, query, key, value, attention_mask, scaling, dropout=0.0, **kwargs):
            if _is_concrete_tensor(query):
                return orig_eager_attn(module, query, key, value, attention_mask, scaling, dropout=dropout, **kwargs)
            key_states = repeat_kv(key, module.num_key_value_groups)
            value_states = repeat_kv(value, module.num_key_value_groups)
            q_len = query.shape[2]
            k_len = key_states.shape[2]
            q_blk_sz = 64
            if q_len < q_blk_sz or q_len % q_blk_sz != 0 or (attention_mask is not None and attention_mask.ndim == 4):
                attn_w = torch.matmul(query, key_states.transpose(2, 3)) * scaling
                if attention_mask is not None:
                    attn_w = attn_w + attention_mask
                attn_w = torch.nn.functional.softmax(attn_w, dim=-1, dtype=torch.float32).to(query.dtype)
                attn_out = torch.matmul(attn_w, value_states).transpose(1, 2).contiguous()
                return attn_out, None

            import jax
            import jax.numpy as jnp
            from torchax.interop import jax_view, torch_view

            q_j = jax_view(query)
            k_j = jax_view(key_states)
            v_j = jax_view(value_states)
            bsz, heads, _, dim = q_j.shape
            n_q = q_len // q_blk_sz
            q_blks = jnp.moveaxis(q_j.reshape(bsz, heads, n_q, q_blk_sz, dim), 2, 0)
            m2d_j = (
                jax_view(attention_mask)
                if (attention_mask is not None and attention_mask.ndim == 2)
                else jnp.ones((bsz, k_len), dtype=jnp.int32)
            )
            chunk_ids = jnp.arange(n_q, dtype=jnp.int32)
            k_idx = jnp.arange(k_len, dtype=jnp.int32)
            orig_dtype = q_j.dtype
            scale_f32 = jnp.float32(scaling)

            @jax.checkpoint
            def _attn_chunk(carry, xs):
                qb, c_idx = xs
                q_idx = c_idx * q_blk_sz + jnp.arange(q_blk_sz, dtype=jnp.int32)
                scores = jnp.matmul(qb, jnp.swapaxes(k_j, -1, -2), preferred_element_type=jnp.float32) * scale_f32
                causal_ok = (k_idx[None, :] <= q_idx[:, None])[None, None, :, :]
                key_ok = (m2d_j[:, None, None, :] != 0)
                allow = causal_ok & key_ok
                row_any = jnp.any(allow, axis=-1, keepdims=True)
                diag_self = (k_idx[None, None, None, :] == q_idx[None, None, :, None])
                allow = jnp.where(row_any, allow, diag_self)
                scores = jnp.where(allow, scores, jnp.float32(-1e30))
                mx = jax.lax.stop_gradient(jnp.max(scores, axis=-1, keepdims=True))
                ex = jnp.where(allow, jnp.exp(scores - mx), jnp.float32(0.0))
                probs = (ex / jnp.sum(ex, axis=-1, keepdims=True)).astype(orig_dtype)
                out_b = jnp.matmul(probs, v_j, preferred_element_type=jnp.float32).astype(orig_dtype)
                return carry, out_b

            _, out_blks = jax.lax.scan(_attn_chunk, jnp.int32(0), (q_blks, chunk_ids))
            out_j = jnp.swapaxes(jnp.moveaxis(out_blks, 0, 2).reshape(bsz, heads, q_len, dim), 1, 2)
            return torch_view(out_j).contiguous(), None

        q35_mod.eager_attention_forward = _patched_eager_attention_forward
        if hasattr(q35_mod, "ALL_ATTENTION_FUNCTIONS"):
            q35_mod.ALL_ATTENTION_FUNCTIONS["eager"] = _patched_eager_attention_forward

    conv1d_patched = getattr(q35_mod, "causal_conv1d_fn", None)
    for submod in model.modules():
        if hasattr(submod, "torch_chunk_gated_delta_rule"):
            submod.torch_chunk_gated_delta_rule = _tpu_scan_chunk_gated_delta_rule
        if conv1d_patched is not None and hasattr(submod, "causal_conv1d_fn"):
            submod.causal_conv1d_fn = conv1d_patched
        if isinstance(submod, torch.nn.Linear) and not getattr(submod.forward, "_tpu_seq_chunked", False):
            def _make_scan_lin(mod_lin):
                def _scan_lin_fwd(x):
                    if _is_concrete_tensor(x) or x.dim() != 3 or x.shape[1] <= 2 * scan_blk or x.shape[1] % scan_blk != 0:
                        return F.linear(x, mod_lin.weight, mod_lin.bias)
                    import jax
                    import jax.numpy as jnp
                    from torchax.interop import jax_view, torch_view

                    bsz, seq_len, cin = x.shape
                    xj = jnp.moveaxis(jax_view(x).reshape(bsz, seq_len // scan_blk, scan_blk, cin), 1, 0)
                    wj = jax_view(mod_lin.weight)
                    bj = jax_view(mod_lin.bias) if mod_lin.bias is not None else None
                    dt = xj.dtype

                    @jax.checkpoint
                    def _lin_step(c, xb):
                        yb = jnp.matmul(xb, jnp.swapaxes(wj, 0, 1), preferred_element_type=jnp.float32)
                        if bj is not None:
                            yb = yb + bj.astype(jnp.float32)
                        return c, yb.astype(dt)

                    _, y_blks = jax.lax.scan(_lin_step, jnp.int32(0), xj)
                    return torch_view(jnp.moveaxis(y_blks, 0, 1).reshape(bsz, seq_len, -1))

                _scan_lin_fwd._tpu_seq_chunked = True  # type: ignore[attr-defined]
                return _scan_lin_fwd

            submod.forward = _make_scan_lin(submod)

    text_mod = getattr(model, "model", model)
    if hasattr(text_mod, "language_model"):
        text_mod = text_mod.language_model
    for layer in getattr(text_mod, "layers", []):
        if hasattr(layer, "mlp") and not getattr(layer.mlp.forward, "_tpu_mlp_chunked", False):
            def _make_chunked_mlp(mf):
                def _c_mlp(x):
                    if _is_concrete_tensor(x) or x.dim() != 3 or x.shape[1] <= scan_blk or x.shape[1] % scan_blk != 0:
                        return mf(x)
                    import jax
                    import jax.numpy as jnp
                    from torchax.interop import jax_view, torch_view

                    bsz, seq_len, dim = x.shape
                    xj = jnp.moveaxis(jax_view(x).reshape(bsz, seq_len // scan_blk, scan_blk, dim), 1, 0)

                    @jax.checkpoint
                    def _m_step(c, xb):
                        return c, jax_view(mf(torch_view(xb)))

                    _, y_blks = jax.lax.scan(_m_step, jnp.int32(0), xj)
                    return torch_view(jnp.moveaxis(y_blks, 0, 1).reshape(bsz, seq_len, dim))

                _c_mlp._tpu_mlp_chunked = True  # type: ignore[attr-defined]
                return _c_mlp

            layer.mlp.forward = _make_chunked_mlp(layer.mlp.forward)

        if hasattr(layer, "linear_attn") and hasattr(layer.linear_attn, "norm") and not getattr(layer.linear_attn.norm.forward, "_tpu_norm_chunked", False):
            def _make_chunked_norm(nf):
                def _c_norm(x, z):
                    if _is_concrete_tensor(x) or x.dim() != 2 or x.shape[0] <= norm_blk or x.shape[0] % norm_blk != 0:
                        return nf(x, z)
                    import jax
                    import jax.numpy as jnp
                    from torchax.interop import jax_view, torch_view

                    nrows, dim = x.shape
                    n_c = nrows // norm_blk
                    xj = jax_view(x).reshape(n_c, norm_blk, dim)
                    zj = jax_view(z).reshape(n_c, norm_blk, dim)

                    @jax.checkpoint
                    def _n_step(c, pair):
                        xb, zb = pair
                        return c, jax_view(nf(torch_view(xb), torch_view(zb)))

                    _, yb = jax.lax.scan(_n_step, jnp.int32(0), (xj, zj))
                    return torch_view(yb.reshape(nrows, dim))

                _c_norm._tpu_norm_chunked = True  # type: ignore[attr-defined]
                return _c_norm

            layer.linear_attn.norm.forward = _make_chunked_norm(layer.linear_attn.norm.forward)

        if not getattr(layer.forward, "_tpu_layer_remat", False):
            def _make_remat_fwd(lf):
                def _remat_fwd(hidden_states, position_embeddings, attention_mask=None, position_ids=None, past_key_values=None, **kw):
                    if _is_concrete_tensor(hidden_states):
                        return lf(
                            hidden_states, position_embeddings=position_embeddings,
                            attention_mask=attention_mask, position_ids=position_ids,
                            past_key_values=past_key_values, **kw
                        )
                    import jax
                    import jax.numpy as jnp
                    from torchax.interop import jax_view, torch_view

                    h_j = jax_view(hidden_states)
                    cos_j, sin_j = jax_view(position_embeddings[0]), jax_view(position_embeddings[1])
                    has_mask = attention_mask is not None
                    m_j = jax_view(attention_mask) if has_mask else jnp.zeros((1,), dtype=jnp.int32)
                    has_pos = position_ids is not None
                    p_j = jax_view(position_ids) if has_pos else jnp.zeros((1,), dtype=jnp.int32)

                    @jax.checkpoint
                    def _pure_layer(hj, cosj, sinj, mj, pj):
                        ht = torch_view(hj)
                        pe = (torch_view(cosj), torch_view(sinj))
                        mt = torch_view(mj) if has_mask else None
                        pt = torch_view(pj) if has_pos else None
                        out_t = lf(
                            ht, position_embeddings=pe, attention_mask=mt,
                            position_ids=pt, past_key_values=None, use_cache=False
                        )
                        return jax_view(out_t)

                    return torch_view(_pure_layer(h_j, cos_j, sin_j, m_j, p_j))

                _remat_fwd._tpu_layer_remat = True  # type: ignore[attr-defined]
                return _remat_fwd

            layer.forward = _make_remat_fwd(layer.forward)

@contextmanager
def _bypass_lm_head(lm_head_mod: torch.nn.Module):
    """Temporarily turn `lm_head` into an identity map so `functional_call` returns response hidden states."""
    orig_fwd = lm_head_mod.forward
    lm_head_mod.forward = lambda x: x  # type: ignore[method-assign]
    try:
        yield
    finally:
        lm_head_mod.forward = orig_fwd  # type: ignore[method-assign]


def _tensor_to_jax_bf16(tensor: torch.Tensor):
    import jax.numpy as jnp

    t = tensor.detach().cpu()
    if t.is_floating_point():
        u16 = t.to(torch.bfloat16).contiguous().view(torch.uint16).numpy()
        return jnp.asarray(u16).view(jnp.bfloat16)
    return jnp.asarray(t.contiguous().numpy())


class TPUOPDWorker(Worker):
    """Multi-host TPU worker implementing OPDWorker's exact RayWorkerGroup RPC contract."""

    def _setup_env_cuda_visible_devices(self):
        os.environ.setdefault("LOCAL_RANK", "0")

    def __init__(self, config: DictConfig, role: str = "actor_rollout"):
        super().__init__()
        self.config = config
        self.role = role
        self._pg: ProcessGroupGloo | None = None
        self.llm = None
        self._engine_core = None
        self._shm_sync_dir: Path | None = None
        self._init_vllm_array_ids: frozenset[int] = frozenset()
        self._grad_accum_fns: tuple[Any, Any] | None = None

    def _configure_libtpu_hbm_limit(self, pci_root: Path = Path("/sys/bus/pci/devices")) -> None:
        """Apply a hardware-aware per-program XLA HBM budget before libtpu initializes.

        In default ('auto') mode, 95 GiB/core TPUs (v5p / v7x) are capped at 58000 MiB so
        XLA's LatencyHidingScheduler does not over-reserve HBM while co-resident with vllm-tpu,
        whereas 16-32 GiB/core TPUs (v4 / v5e / v6e) remain uncapped. Set OPD_TPU_MAX_HBM_MIB
        to a positive integer to override, or to '0'/'off'/'none' to disable capping completely.
        """
        try:
            opd_cfg = OmegaConf.to_container(self.config.opd, resolve=True) if "opd" in self.config else {}
            eval_only = bool(isinstance(opd_cfg, dict) and opd_cfg.get("evaluation_only", False))
        except Exception:
            eval_only = False
        cur_args = os.environ.get("LIBTPU_INIT_ARGS", "")
        if eval_only or "--xla_tpu_max_hbm_size_mib" in cur_args:
            return
        raw_mib = os.environ.get("OPD_TPU_MAX_HBM_MIB", "auto").strip()
        low = raw_mib.lower()
        if low in {"0", "off", "none", "disable", "disabled", "unlimited"}:
            return
        if not raw_mib or low == "auto":
            cap_mib = _detect_auto_tpu_max_hbm_mib(pci_root=pci_root)
        else:
            cap_mib = int(raw_mib)
        if cap_mib is not None and cap_mib > 0:
            os.environ["LIBTPU_INIT_ARGS"] = f"{cur_args.strip()} --xla_tpu_max_hbm_size_mib={cap_mib}".strip()

    def _init_gloo(self):
        if self.world_size <= 1 or self._pg is not None:
            return
        master_addr = getattr(self, "_master_addr", None) or os.environ["MASTER_ADDR"]
        master_port = int(os.environ.get("MOPD_TPU_GLOO_PORT", "29519"))
        timeout = timedelta(seconds=int(os.environ.get("MOPD_TPU_GLOO_TIMEOUT", "3600")))
        self._gloo_timeout = timeout
        store = TCPStore(
            host_name=master_addr,
            port=master_port,
            world_size=self.world_size,
            is_master=(self.rank == 0),
            timeout=timeout,
        )
        self._pg = ProcessGroupGloo(store, self.rank, self.world_size, timeout)

    def _gloo_allreduce_sum(self, tensor: torch.Tensor) -> torch.Tensor:
        if self._pg is not None and self.world_size > 1:
            opts = AllreduceOptions()
            opts.reduceOp = ReduceOp.SUM
            opts.timeout = getattr(self, "_gloo_timeout", timedelta(seconds=3600))
            self._pg.allreduce([tensor], opts).wait()
        return tensor

    def _gloo_allreduce_max(self, tensor: torch.Tensor) -> torch.Tensor:
        if self._pg is not None and self.world_size > 1:
            opts = AllreduceOptions()
            opts.reduceOp = ReduceOp.MAX
            opts.timeout = getattr(self, "_gloo_timeout", timedelta(seconds=3600))
            self._pg.allreduce([tensor], opts).wait()
        return tensor

    def _gloo_barrier(self):
        if self._pg is not None and self.world_size > 1:
            dummy = torch.zeros(1, dtype=torch.int64)
            self._gloo_allreduce_sum(dummy)

    @register(dispatch_mode=Dispatch.ONE_TO_ALL)
    def init_model(self):
        resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
        os.environ["VLLM_ENABLE_V1_MULTIPROCESSING"] = "0"
        self._configure_libtpu_hbm_limit()

        import jax
        from jax.sharding import Mesh, NamedSharding, PartitionSpec as P
        import torchax
        from vllm import LLM, SamplingParams
        from opd.benchmarks.devices import patch_tpu_cleanup

        patch_tpu_cleanup()
        # Bind Gloo TCPStore before vLLM initializes or mutates MASTER_ADDR/MASTER_PORT.
        self._init_gloo()
        self.local_devs = jax.local_devices(backend="tpu")
        self.num_local_cores = len(self.local_devs)
        if self.num_local_cores < 1:
            raise RuntimeError("No local TPU devices detected in TPUOPDWorker")
        local_ids = [int(d.id) for d in self.local_devs]
        self.mesh = Mesh(np.array(self.local_devs), ("dp",))
        self.rep_sharding = NamedSharding(self.mesh, P())
        self.dp_sharding = NamedSharding(self.mesh, P("dp"))
        self._torchax_env = torchax.default_env()

        self._model_path = str(Path(self.config.model.path).resolve())
        tmp_base = _local_stage_base()
        _cleanup_orphan_stage_dirs(
            tmp_base,
            Path("/tmp"),
            Path("/tmp/tpu_logs"),
            Path("/tmp/tpu_logs/mopd-stage"),
            Path("/dev/shm"),
            Path("/dev/shm/mopd-stage"),
        )
        self._shm_sync_dir = tmp_base / f"mopd_vllm_sync_{os.getpid()}"
        staged_student = _stage_checkpoint_from_gcs(self._model_path, self._shm_sync_dir)
        if staged_student == self._model_path:
            self._shm_sync_dir.mkdir(parents=True, exist_ok=True)
            for item in Path(self._model_path).iterdir():
                if item.is_file() and not item.name.endswith(".safetensors") and item.name != "model.safetensors.index.json":
                    shutil.copy2(item, self._shm_sync_dir / item.name)

        self.tokenizer = hf_tokenizer(staged_student)
        self.processor = hf_processor(staged_student)
        self.generation_config = get_generation_config(staged_student)
        self.pad_token_id = self.tokenizer.pad_token_id

        max_model_len = int(self.config.rollout.max_model_len or (self.config.rollout.prompt_length + self.config.rollout.response_length))
        # Unified vLLM KV allocation cap across all model scales so training has ample HBM headroom.
        vllm_mem_cap = float(os.environ.get("OPD_VLLM_MEM_UTIL_CAP", "0.15"))
        vllm_mem_util = min(float(self.config.rollout.gpu_memory_utilization), vllm_mem_cap)
        max_num_seqs = int(self.config.rollout.get("max_num_seqs", 32))
        max_batched = min(max_model_len, int(self.config.rollout.get("max_num_batched_tokens", 8192)))

        print(
            f"[TPUOPDWorker rank={self.rank}/{self.world_size}] Starting vLLM TP={self.num_local_cores} "
            f"on device_indexes={local_ids} (max_model_len={max_model_len}, mem_util={vllm_mem_util:.2f})",
            flush=True,
        )
        self.llm = LLM(
            model=staged_student,
            dtype="bfloat16",
            tensor_parallel_size=self.num_local_cores,
            data_parallel_size=1,
            max_model_len=max_model_len,
            gpu_memory_utilization=vllm_mem_util,
            max_num_seqs=max_num_seqs,
            max_num_batched_tokens=max_batched,
            enable_chunked_prefill=True,
            enable_prefix_caching=(os.environ.get("OPD_DISABLE_PREFIX_CACHE", "1") != "1"),
            limit_mm_per_prompt={"image": 0, "video": 0},
            additional_config={"sharding": {"sharding_strategy": {"device_indexes": local_ids}}},
            seed=int(self.config.rollout.get("seed", 0)),
        )
        ec = self.llm.llm_engine.engine_core
        self._engine_core = ec
        inner = getattr(ec, "engine_core", ec)
        self._tpu_worker = inner.model_executor.driver_worker.worker
        self._model_runner = self._tpu_worker.model_runner
        self._init_vllm_array_ids = frozenset(
            id(x) for x in jax.tree_util.tree_leaves(getattr(self._model_runner, "state", None))
        )

        self.sampling_params = SamplingParams(
            n=1,
            temperature=float(self.config.rollout.temperature),
            top_p=float(self.config.rollout.top_p),
            top_k=int(self.config.rollout.top_k),
            max_tokens=int(self.config.rollout.response_length),
            detokenize=False,
        )


        # Load FP32 master student model + optimizer + scheduler on CPU, then free staged safetensors.
        self.actor_module, self._checkpoint_dtypes = _load_hf_model_cpu(staged_student, dtype=torch.float32)
        if staged_student == str(self._shm_sync_dir):
            for sf in self._shm_sync_dir.glob("*.safetensors"):
                sf.unlink(missing_ok=True)
            (self._shm_sync_dir / "model.safetensors.index.json").unlink(missing_ok=True)
        optim_cfg = self.config.actor.optim
        self.actor_optimizer = torch.optim.AdamW(
            self.actor_module.parameters(),
            lr=float(optim_cfg.lr),
            betas=tuple(optim_cfg.get("betas", (0.9, 0.999))),
            weight_decay=float(optim_cfg.get("weight_decay", 0.0)),
        )
        total_steps = int(optim_cfg.get("total_training_steps", 1))
        warmup_steps = int(optim_cfg.get("lr_warmup_steps", -1))
        if warmup_steps < 0:
            warmup_steps = int(float(optim_cfg.get("lr_warmup_steps_ratio", 0.0)) * total_steps)
        warmup_style = optim_cfg.get("warmup_style", "constant")
        if warmup_style == "constant":
            self.actor_lr_scheduler = get_constant_schedule_with_warmup(self.actor_optimizer, num_warmup_steps=warmup_steps)
        elif warmup_style == "cosine":
            self.actor_lr_scheduler = get_cosine_schedule_with_warmup(
                self.actor_optimizer,
                num_warmup_steps=warmup_steps,
                num_training_steps=total_steps,
                min_lr_ratio=float(optim_cfg.get("min_lr_ratio", 0.0)),
                num_cycles=float(optim_cfg.get("num_cycles", 0.5)),
            )
        else:
            raise NotImplementedError(f"Unsupported warmup_style: {warmup_style}")

        self._student_params_jax = self._replicate_module_params_to_tpu(self.actor_module)
        self._student_buffers_jax = self._replicate_module_buffers_to_tpu(self.actor_module)

        self.opd_config = OmegaConf.to_container(self.config.opd, resolve=True)
        for plugin in self.opd_config.get("plugins", []):
            load_method_plugin(plugin)
        self.method = get_method(self.opd_config["method"], self.opd_config["method_config"])
        self._checked_requirements()

        self._teacher_cpu_cache: dict[str, dict[str, Any]] = {}
        self._teacher_arch_by_sig: dict[Any, dict[str, Any]] = {}
        self._teacher_sig_by_path: dict[str, Any] = {}
        self._active_teacher_path: str | None = None
        self._active_teacher_jax: dict[str, Any] | None = None
        self._reference_path: str | None = None
        self._reference_jax: dict[str, Any] | None = None
        self._compiled_scorers: dict[tuple, Any] = {}
        self._compiled_grad_fns: dict[tuple, Any] = {}
        self._register_student_arch()

        if not self.opd_config.get("evaluation_only", False):
            init_teacher = str(Path(self.opd_config["teacher_path"]).resolve())
            self._ensure_teacher_cached(init_teacher)
            self._activate_teacher(init_teacher)
            if "reference_log_probs" in self.method.requirements:
                ref_path = str(Path(self.opd_config["reference_path"]).resolve())
                self._reference_path = ref_path
                self._ensure_teacher_cached(ref_path)
                # Keep frozen reference cached in CPU RAM and stream on-demand during score_batch
                # so student + active_teacher + reference never occupy 3x 18 GiB HBM simultaneously on 9B.
                self._reference_jax = None

    def _param_sharding(self, shape: tuple[int, ...]):
        from jax.sharding import NamedSharding, PartitionSpec as P
        if self.num_local_cores > 1 and len(shape) >= 1 and shape[0] % self.num_local_cores == 0:
            return NamedSharding(self.mesh, P("dp", *([None] * (len(shape) - 1))))
        return self.rep_sharding

    @staticmethod
    def _delete_jax_arrays(tree: Any, protected_ids: set[int] | frozenset[int] = frozenset()) -> None:
        if tree is None:
            return
        try:
            import jax
            leaves = jax.tree_util.tree_leaves(tree)
        except Exception:
            leaves = list(tree.values()) if isinstance(tree, dict) else ([tree] if not isinstance(tree, (list, tuple)) else list(tree))
        seen: set[int] = set()
        for leaf in leaves:
            lid = id(leaf)
            if lid in protected_ids or lid in seen:
                continue
            seen.add(lid)
            delete_fn = getattr(leaf, "delete", None)
            is_deleted_fn = getattr(leaf, "is_deleted", None)
            if callable(delete_fn):
                try:
                    if not (callable(is_deleted_fn) and is_deleted_fn()):
                        delete_fn()
                except Exception:
                    pass

    def _protected_array_ids(self, *extra_trees: Any) -> set[int]:
        ids: set[int] = set(getattr(self, "_init_vllm_array_ids", ()))
        try:
            import jax
            gather = jax.tree_util.tree_leaves
        except Exception:
            gather = lambda t: list(t.values()) if isinstance(t, dict) else []
        for tree in (
            getattr(self, "_student_params_jax", None),
            getattr(self, "_student_buffers_jax", None),
            *extra_trees,
        ):
            if tree is not None:
                for leaf in gather(tree):
                    ids.add(id(leaf))
        return ids

    @staticmethod
    def _jax_grad_to_f32_np(g: Any) -> np.ndarray:
        import jax.numpy as jnp
        arr = np.asarray(g)
        if getattr(g, "dtype", None) == jnp.bfloat16 or arr.dtype.name == "bfloat16":
            u16 = np.ascontiguousarray(arr).view(np.uint16).copy()
            return torch.from_numpy(u16).view(torch.bfloat16).float().numpy()
        return np.array(arr, dtype=np.float32, copy=True)

    def _get_grad_accum_fns(self):
        if self._grad_accum_fns is not None:
            return self._grad_accum_fns
        import functools
        import jax
        import jax.numpy as jnp

        s_out_shardings = {name: self._param_sharding(shape) for name, shape in self._student_arch_sig}

        @functools.partial(jax.jit, out_shardings=s_out_shardings, donate_argnums=(0,))
        def init_f32(c_grads):
            return jax.tree_util.tree_map(lambda g: g.astype(jnp.float32), c_grads)

        @functools.partial(jax.jit, out_shardings=s_out_shardings, donate_argnums=(0, 1))
        def add_f32(acc_f32, c_grads):
            return jax.tree_util.tree_map(lambda a, g: a + g.astype(jnp.float32), acc_f32, c_grads)

        self._grad_accum_fns = (init_f32, add_f32)
        return self._grad_accum_fns

    def _finalize_accum_grads_to_f32_np(self, accum_grads_jax: dict[str, Any]) -> dict[str, np.ndarray]:
        import jax

        host_grads = jax.device_get(accum_grads_jax)
        self._delete_jax_arrays(accum_grads_jax, self._protected_array_ids())
        return {
            name: (
                np.array(arr, dtype=np.float32, copy=True)
                if getattr(arr, "dtype", None) == np.float32
                else self._jax_grad_to_f32_np(arr)
            )
            for name, arr in host_grads.items()
        }

    def _replicate_module_params_to_tpu(self, module: torch.nn.Module) -> dict[str, Any]:
        import jax
        return {
            name: jax.device_put(_tensor_to_jax_bf16(param), self._param_sharding(tuple(param.shape)))
            for name, param in module.named_parameters()
        }

    def _replicate_module_buffers_to_tpu(self, module: torch.nn.Module) -> dict[str, Any]:
        import jax
        return {
            name: jax.device_put(_tensor_to_jax_bf16(buf), self.rep_sharding)
            for name, buf in module.named_buffers()
        }

    @staticmethod
    def _inspect_causal_lm(mod: torch.nn.Module) -> dict[str, Any]:
        from opd.scoring.representations import decoder_backbone

        lm_head_mod = mod.get_output_embeddings()
        if lm_head_mod is None:
            raise RuntimeError("Model does not expose get_output_embeddings()")
        w_key = next(name for name, p in mod.named_parameters() if p is lm_head_mod.weight)
        bias_obj = getattr(lm_head_mod, "bias", None)
        b_key = (
            next((name for name, p in mod.named_parameters() if p is bias_obj), None)
            if bias_obj is not None
            else None
        )
        vocab_size = int(lm_head_mod.weight.shape[0])
        v_pad = ((vocab_size + 127) // 128) * 128
        try:
            bb = decoder_backbone(mod)
            hidden_size = int(bb.config.hidden_size)
            num_layers = len(bb.layers)
        except ValueError:
            hidden_size, num_layers = 0, 0
        return {
            "lm_head": lm_head_mod,
            "w_key": w_key,
            "b_key": b_key,
            "vocab_size": vocab_size,
            "v_pad": v_pad,
            "hidden_size": hidden_size,
            "num_layers": num_layers,
        }

    _FORWARD_CACHE_ATTRS = (
        "_compiled_scorers",
        "_compiled_ref_scorers",
        "_compiled_teacher_backbones",
        "_compiled_student_topk_scorers",
        "_compiled_query_scorers",
        "_compiled_hidden_extractors",
    )
    _GRAD_CACHE_ATTRS = (
        "_compiled_grad_fns",
        "_compiled_latent_grad_fns",
    )

    def _register_student_arch(self):
        s_sig = tuple((k, tuple(p.shape)) for k, p in self.actor_module.named_parameters())
        info = self._inspect_causal_lm(self.actor_module)
        info["mod"] = self.actor_module
        info["buffers"] = self._student_buffers_jax
        info["sig"] = s_sig
        self._student_arch_sig = s_sig
        self._teacher_arch_by_sig[s_sig] = info

    def _arch_for_path(self, resolved_path: str | None) -> dict[str, Any]:
        if resolved_path is None or resolved_path not in self._teacher_sig_by_path:
            return self._teacher_arch_by_sig[self._student_arch_sig]
        return self._teacher_arch_by_sig[self._teacher_sig_by_path[resolved_path]]

    @staticmethod
    def _lru_lookup(cache: dict[Any, Any], key: Any) -> Any | None:
        if key not in cache:
            return None
        fn = cache.pop(key)
        cache[key] = fn
        return fn

    @staticmethod
    def _clear_jit_fn(fn: Any) -> None:
        clear = getattr(fn, "clear_cache", None)
        if callable(clear):
            try:
                clear()
            except Exception:
                pass

    def _clear_cache_attrs(self, *attrs: str) -> None:
        cleared = False
        for attr in attrs:
            d = getattr(self, attr, None)
            if isinstance(d, dict) and d:
                for fn in list(d.values()):
                    self._clear_jit_fn(fn)
                d.clear()
                cleared = True
        if cleared:
            gc.collect()

    def _prepare_hbm_for_scoring(self, chunk_specs: list[tuple]) -> None:
        old_ref = self._reference_jax
        self._reference_jax = None
        if old_ref is not None:
            self._delete_jax_arrays(old_ref, self._protected_array_ids(self._active_teacher_jax))

    def _call_with_hbm_oom_retry(self, run_fn):
        try:
            return run_fn()
        except Exception as exc:
            msg = str(exc)
            if "RESOURCE_EXHAUSTED" not in msg and "RuntimeProgramAllocationFailure" not in msg:
                raise
            self._clear_cache_attrs(*self._FORWARD_CACHE_ATTRS, *self._GRAD_CACHE_ATTRS)
            gc.collect()
            return run_fn()

    @staticmethod
    def _lru_store(cache: dict[Any, Any], key: Any, fn: Any) -> Any:
        max_entries = max(1, int(os.environ.get("OPD_MAX_COMPILED_BUCKETS", "16")))
        evicted = False
        while len(cache) >= max_entries:
            old_fn = cache.pop(next(iter(cache)))
            TPUOPDWorker._clear_jit_fn(old_fn)
            evicted = True
        if evicted:
            gc.collect()
        cache[key] = fn
        return fn

    def _ensure_teacher_cached(self, resolved_path: str):
        if resolved_path in self._teacher_cpu_cache:
            val = self._teacher_cpu_cache.pop(resolved_path)
            self._teacher_cpu_cache[resolved_path] = val
            return
        if not hasattr(self, "pool_paths"):
            max_cpu = max(2, int(os.environ.get("OPD_MAX_CPU_TEACHERS", "8")))
            pinned = {self._reference_path, self._active_teacher_path}
            for k in list(self._teacher_cpu_cache.keys()):
                if len(self._teacher_cpu_cache) < max_cpu:
                    break
                if k not in pinned:
                    del self._teacher_cpu_cache[k]
            gc.collect()
        tmp_base = _local_stage_base()
        stage_dir = tmp_base / f"mopd_teacher_stage_{os.getpid()}"
        staged = _stage_checkpoint_from_gcs(resolved_path, stage_dir)
        try:
            validate_tokenizers(self.tokenizer, hf_tokenizer(staged))
            teacher_mod, _ = _load_hf_model_cpu(staged, dtype=torch.bfloat16)
            t_sig = tuple((k, tuple(p.shape)) for k, p in teacher_mod.named_parameters())
            cpu_params = {
                name: param.detach().to(torch.bfloat16).contiguous().view(torch.uint16).numpy().copy()
                for name, param in teacher_mod.named_parameters()
            }
            self._teacher_sig_by_path[resolved_path] = t_sig
            if t_sig not in self._teacher_arch_by_sig:
                t_info = self._inspect_causal_lm(teacher_mod)
                s_vocab = self._teacher_arch_by_sig[self._student_arch_sig]["vocab_size"]
                if t_info["vocab_size"] != s_vocab:
                    raise ValueError(
                        f"Teacher logit vocabulary ({t_info['vocab_size']}) differs from student ({s_vocab})"
                    )
                teacher_mod.eval()
                teacher_mod.requires_grad_(False)
                t_info["mod"] = teacher_mod
                t_info["buffers"] = self._replicate_module_buffers_to_tpu(teacher_mod)
                t_info["sig"] = t_sig
                self._teacher_arch_by_sig[t_sig] = t_info
            else:
                del teacher_mod
            self._teacher_cpu_cache[resolved_path] = cpu_params
        finally:
            if stage_dir.exists():
                shutil.rmtree(stage_dir, ignore_errors=True)

    def _put_cpu_params_to_tpu(self, cpu_params: dict[str, np.ndarray]) -> dict[str, Any]:
        import jax
        import jax.numpy as jnp
        return {
            name: jax.device_put(jnp.asarray(arr).view(jnp.bfloat16), self._param_sharding(tuple(arr.shape)))
            for name, arr in cpu_params.items()
        }

    def _activate_teacher(self, resolved_path: str):
        if self._active_teacher_path == resolved_path and self._active_teacher_jax is not None:
            return
        self._ensure_teacher_cached(resolved_path)
        # Defer TPU HBM placement until score_batch/update_opd so rollout keeps maximum free HBM.
        if self._active_teacher_path != resolved_path:
            old_t = self._active_teacher_jax
            self._active_teacher_jax = None
            self._active_teacher_path = resolved_path
            if old_t is not None:
                self._delete_jax_arrays(old_t, self._protected_array_ids())
                gc.collect()

    def _sync_student_to_tpu_and_vllm(self) -> float:
        """Push updated FP32 master weights to both JAX training shardings and live vllm-tpu."""
        import jax
        from safetensors.torch import save_file

        t0 = time.perf_counter()
        old_student = self._student_params_jax
        self._student_params_jax = None
        if old_student is not None:
            self._delete_jax_arrays(old_student, self._protected_array_ids(getattr(self._model_runner, "state", None)))
            del old_student

        if self._shm_sync_dir is None:
            tmp_base = _local_stage_base()
            self._shm_sync_dir = tmp_base / f"mopd_vllm_sync_{os.getpid()}"
            self._shm_sync_dir.mkdir(parents=True, exist_ok=True)
            for item in Path(self._model_path).iterdir():
                if item.is_file() and not item.name.endswith(".safetensors") and item.name != "model.safetensors.index.json":
                    shutil.copy2(item, self._shm_sync_dir / item.name)

        safetensors_file = self._shm_sync_dir / "model.safetensors"
        sd_items = list(self.actor_module.state_dict().items())
        n_workers = min(16, max(1, os.cpu_count() or 8), max(1, len(sd_items)))

        def _cast_one(pair: tuple[str, torch.Tensor]) -> tuple[str, torch.Tensor]:
            name, tensor = pair
            target_dtype = self._checkpoint_dtypes.get(name, torch.bfloat16)
            return name, tensor.detach().to(dtype=target_dtype, device="cpu").contiguous()

        if n_workers > 1 and len(sd_items) > 8:
            with ThreadPoolExecutor(max_workers=n_workers) as pool:
                export_tensors = dict(pool.map(_cast_one, sd_items))
        else:
            export_tensors = dict(map(_cast_one, sd_items))
        del sd_items
        save_file(export_tensors, str(safetensors_file))
        del export_tensors

        wrapper = self._model_runner.model
        orig_model_str = wrapper.vllm_config.model_config.model
        orig_runner_mod = wrapper.model
        orig_pooler = getattr(wrapper, "_pooler", None)
        orig_mm = getattr(wrapper, "_mm_encoder_jit_manager", None)
        new_state = None
        replaced_arrays: list[Any] = []
        try:
            wrapper.vllm_config.model_config.model = str(self._shm_sync_dir)
            new_state, _ = wrapper.load_weights()
            for key, arr in new_state.items():
                if key in self._model_runner.state and not key.endswith("rotary_emb.cos_sin_cache"):
                    prev = self._model_runner.state[key]
                    self._model_runner.state[key] = arr
                    if prev is not arr:
                        replaced_arrays.append(prev)
            self._tpu_worker.refresh_model_state_leaves()
            if os.environ.get("OPD_DISABLE_PREFIX_CACHE", "1") != "1":
                self.llm.llm_engine.reset_prefix_cache()
            jax.effects_barrier()
        finally:
            wrapper.model = orig_runner_mod
            wrapper._pooler = orig_pooler
            wrapper._mm_encoder_jit_manager = orig_mm
            wrapper.vllm_config.model_config.model = orig_model_str
            if safetensors_file.exists():
                safetensors_file.unlink()
            live_vllm_ids = self._protected_array_ids(getattr(self._model_runner, "state", None))
            if replaced_arrays:
                self._delete_jax_arrays(replaced_arrays, live_vllm_ids)
                replaced_arrays.clear()
            if new_state is not None:
                self._delete_jax_arrays(new_state, live_vllm_ids)
                new_state = None
            gc.collect()

        self._student_params_jax = self._replicate_module_params_to_tpu(self.actor_module)
        return time.perf_counter() - t0

    @register(dispatch_mode=Dispatch.ONE_TO_ALL)
    def close_engine(self):
        if self._shm_sync_dir is not None and self._shm_sync_dir.exists():
            shutil.rmtree(self._shm_sync_dir, ignore_errors=True)
        if self._engine_core is not None:
            shutdown = getattr(self._engine_core, "shutdown", None)
            if shutdown is not None:
                shutdown()
            self._engine_core = None
        self.llm = None
        self._pg = None

    @register(dispatch_mode=Dispatch.ONE_TO_ALL)
    def select_domain(self, teacher_path, response_length, prompt_length, seed):
        path = str(Path(teacher_path).resolve())
        self._activate_teacher(path)
        self.config.rollout.response_length = int(response_length)
        self.config.rollout.prompt_length = int(prompt_length)
        self.sampling_params.max_tokens = int(response_length)
        return {"teacher": path, "cached_teachers": len(self._teacher_cpu_cache)}

    @contextmanager
    def _override_sampling(self, **kwargs):
        saved = {}
        for k, v in kwargs.items():
            if hasattr(self.sampling_params, k):
                saved[k] = getattr(self.sampling_params, k)
                setattr(self.sampling_params, k, v)
        try:
            yield self.sampling_params
        finally:
            for k, v in saved.items():
                setattr(self.sampling_params, k, v)

    @register(dispatch_mode=Dispatch.DP_COMPUTE_PROTO)
    def generate_sequences(self, prompts: DataProto) -> DataProto:
        from vllm import SamplingParams

        idx = prompts.batch["input_ids"]
        attention_mask = prompts.batch["attention_mask"]
        position_ids = prompts.batch["position_ids"]
        eos_token_id = prompts.meta_info.get("eos_token_id", self.tokenizer.eos_token_id)
        batch_size = idx.size(0)

        non_tensor_batch = dict(prompts.non_tensor_batch)
        raw_ids = non_tensor_batch.pop("raw_prompt_ids", None)
        non_tensor_batch.pop("validation_seed", None)
        if raw_ids is None:
            raw_ids = []
            for i in range(batch_size):
                nz = torch.nonzero(idx[i] != self.pad_token_id, as_tuple=False)
                start = int(nz[0][0]) if len(nz) > 0 else idx.size(1) - 1
                raw_ids.append(idx[i, start:].tolist())

        resp_cap = int(self.config.rollout.response_length)
        max_model_len = int(self.llm.llm_engine.model_config.max_model_len)
        max_prompt_cap = max(1, max_model_len - resp_cap)

        vllm_inputs = []
        for item in raw_ids:
            if isinstance(item, np.ndarray):
                item = item.tolist()
            elif not isinstance(item, list):
                item = list(item)
            if len(item) > max_prompt_cap:
                item = item[-max_prompt_cap:]
            vllm_inputs.append({"prompt_token_ids": item})

        do_sample = prompts.meta_info.get("do_sample", True)
        is_validate = prompts.meta_info.get("validate", False)
        if not do_sample:
            sp_kwargs: dict[str, Any] = {
                "n": 1,
                "temperature": 0.0,
                "top_p": 1.0,
                "top_k": -1,
                "min_p": 0.0,
                "max_tokens": resp_cap,
            }
        elif is_validate:
            val_temp = float(self.config.rollout.val_kwargs.temperature)
            sp_kwargs = {
                "n": 1,
                "temperature": val_temp,
                "top_p": 1.0 if val_temp == 0.0 else float(self.config.rollout.val_kwargs.top_p),
                "top_k": -1 if val_temp == 0.0 else int(self.config.rollout.val_kwargs.top_k),
                "max_tokens": resp_cap,
            }
        else:
            rollout_temp = float(self.config.rollout.temperature)
            sp_kwargs = {
                "n": 1,
                "temperature": rollout_temp,
                "top_p": 1.0 if rollout_temp == 0.0 else float(self.config.rollout.top_p),
                "top_k": -1 if rollout_temp == 0.0 else int(self.config.rollout.top_k),
                "max_tokens": resp_cap,
            }

        stop = prompts.meta_info.get("stop")
        if stop:
            merged_stop = list(dict.fromkeys([*(self.sampling_params.stop or []), *stop]))
            sp_kwargs.update(stop=merged_stop, include_stop_str_in_output=True, detokenize=True)
        else:
            sp_kwargs["detokenize"] = False

        # Keep TPU engine RNG (seed=None) to avoid per-request JAX graph recompilation.
        sp_kwargs["seed"] = None
        params = SamplingParams(**sp_kwargs)
        outputs = self.llm.generate(prompts=vllm_inputs, sampling_params=params, use_tqdm=False)

        response_lists = [list(out.outputs[0].token_ids) for out in outputs]
        finish_reasons = np.array([out.outputs[0].finish_reason for out in outputs], dtype=object)
        response_lengths = torch.tensor([len(r) for r in response_lists], dtype=torch.long)
        response = pad_2d_list_to_length(response_lists, self.pad_token_id, max_length=resp_cap).to(idx.device)
        rollout_log_probs = torch.full((batch_size, resp_cap), -1.0, dtype=torch.float32, device=idx.device)
        seq = torch.cat([idx, response], dim=-1)

        delta_pos = torch.arange(1, resp_cap + 1, device=position_ids.device).unsqueeze(0).expand(batch_size, -1)
        if position_ids.dim() == 3:
            delta_pos = delta_pos.view(batch_size, 1, -1).expand(batch_size, position_ids.size(1), -1)
        response_position_ids = position_ids[..., -1:] + delta_pos
        full_position_ids = torch.cat([position_ids, response_position_ids], dim=-1)

        response_attention_mask = get_response_mask(response_id=response, eos_token=eos_token_id, dtype=attention_mask.dtype)
        response_attention_mask *= (torch.arange(resp_cap, device=response.device)[None, :] < response_lengths.to(response.device)[:, None]).to(attention_mask.dtype)
        full_attention_mask = torch.cat([attention_mask, response_attention_mask], dim=-1)

        batch = TensorDict(
            {
                "prompts": idx,
                "responses": response,
                "input_ids": seq,
                "rollout_log_probs": rollout_log_probs,
                "attention_mask": full_attention_mask,
                "position_ids": full_position_ids,
            },
            batch_size=batch_size,
        )
        non_tensor_batch["finish_reason"] = finish_reasons
        non_tensor_batch["generated_tokens"] = response_lengths.cpu().numpy()
        return DataProto(batch=batch, non_tensor_batch=non_tensor_batch)

    @register(dispatch_mode=Dispatch.DP_COMPUTE_PROTO)
    def generate_validation(self, prompts: DataProto) -> DataProto:
        settings = prompts.meta_info["validation_settings"]
        prev_resp = self.config.rollout.response_length
        prev_prompt = self.config.rollout.prompt_length
        prev_temp = self.config.rollout.val_kwargs.temperature
        prev_max_tok = self.sampling_params.max_tokens
        try:
            self.config.rollout.response_length = int(settings["response_length"])
            self.config.rollout.prompt_length = int(settings["prompt_length"])
            self.config.rollout.val_kwargs.temperature = float(settings["temperature"])
            self.sampling_params.max_tokens = int(settings["response_length"])
            result = self.generate_sequences(prompts)
            tokens = np.empty(len(result), dtype=object)
            for i, length in enumerate(result.non_tensor_batch["generated_tokens"]):
                tokens[i] = result.batch["responses"][i, : int(length)].tolist()
            return DataProto.from_dict(
                non_tensors={
                    "response_token_ids": tokens,
                    "finish_reason": result.non_tensor_batch["finish_reason"],
                }
            )
        finally:
            self.config.rollout.response_length = prev_resp
            self.config.rollout.prompt_length = prev_prompt
            self.config.rollout.val_kwargs.temperature = prev_temp
            self.sampling_params.max_tokens = prev_max_tok

    def _checked_requirements(self):
        req = self.method.requirements
        unknown = req - {field.name for field in fields(DistillationBatch)}
        if unknown:
            raise ValueError(f"Unsupported distillation features: {sorted(unknown)}")
        if "old_student_full_log_probs" in req:
            raise ValueError("old_student_full_log_probs is not streamed by the shared worker")
        return req

    def _sort_dataproto_by_seq_len(self, data: DataProto) -> tuple[DataProto, torch.Tensor]:
        """Stable-sort sequences ascending by effective prompt length to group identical XLA buckets
        together (eliminating bucket-thrashing recompiles when OPD_MAX_COMPILED_BUCKETS=1) and minimize
        per-DP-chunk padding waste. Returns (sorted_data, inv_perm) where tensor[inv_perm] restores caller order.
        """
        n = len(data)
        ident = torch.arange(n, dtype=torch.long)
        if n <= self.num_local_cores or data.batch is None or "attention_mask" not in data.batch.keys():
            return data, ident
        td = data.batch
        orig_resp_len = int(td["responses"].shape[1]) if "responses" in td.keys() else 0
        full_len = int(td["attention_mask"].shape[1])
        prompt_len = full_len - orig_resp_len
        if prompt_len <= 1:
            return data, ident
        pm = td["attention_mask"][:, :prompt_len] != 0
        has_any = pm.any(dim=1)
        first_nz = torch.argmax(pm.to(torch.int32), dim=1)
        eff_prompt = torch.where(has_any, prompt_len - first_nz, torch.ones_like(first_nz)).cpu().tolist()
        order = sorted(range(n), key=lambda idx: eff_prompt[idx])
        if order == list(range(n)):
            return data, ident
        perm = torch.tensor(order, dtype=torch.long)
        inv_perm = torch.empty_like(perm)
        inv_perm[perm] = ident
        return data.select_idxs(perm), inv_perm

    def _prepare_dp_chunk(self, chunk_td: TensorDict) -> tuple[dict[str, Any], int, int, int, int]:
        """Pad response and total sequence lengths to powers of two and pad batch to num_local_cores along DP axis.

        TPUv7 (deepsea/jellyfish) XLA's VMEM window explorer requires power-of-two static window bounds
        across reshaped GatedDeltaNet chunk dimensions during backward fusion emission. Padding both
        `resp_bucket` (>= 64) and `total_seq` (>= 2 * resp_bucket) to powers of two guarantees power-of-two
        sequence, chunk-count (total_seq // 64), and lm_head slice (2 * resp_bucket) dimensions while
        keeping causal states on real tokens mathematically invariant (right-padded masks are zero).
        """
        import jax
        import jax.numpy as jnp

        actual_n = chunk_td.batch_size[0]
        responses = chunk_td["responses"]
        input_ids = chunk_td["input_ids"]
        attention_mask = chunk_td["attention_mask"]
        position_ids = chunk_td["position_ids"]
        response_mask = chunk_td["response_mask"]

        orig_resp_len = int(responses.shape[1])
        prompt_len = int(input_ids.shape[1]) - orig_resp_len
        if prompt_len > 1:
            prompt_mask = attention_mask[:, :prompt_len]
            valid_cols = torch.nonzero(prompt_mask.any(dim=0), as_tuple=False)
            trim_left = int(valid_cols[0][0]) if len(valid_cols) > 0 else prompt_len - 1
            if trim_left > 0:
                input_ids = input_ids[:, trim_left:]
                attention_mask = attention_mask[:, trim_left:]
                position_ids = position_ids[..., trim_left:]
                prompt_len -= trim_left

        resp_bucket = _prompt_bucket(max(64, orig_resp_len))
        pad_right = resp_bucket - orig_resp_len

        if pad_right > 0:
            r_ids = torch.full((actual_n, pad_right), self.pad_token_id, dtype=responses.dtype)
            responses = torch.cat([responses, r_ids], dim=-1)
            input_ids = torch.cat([input_ids, r_ids.to(input_ids.dtype)], dim=-1)
            r_msk = torch.zeros((actual_n, pad_right), dtype=attention_mask.dtype)
            attention_mask = torch.cat([attention_mask, r_msk], dim=-1)
            r_pos_delta = torch.arange(1, pad_right + 1, dtype=position_ids.dtype)
            if position_ids.dim() == 3:
                r_pos = position_ids[..., -1:] + r_pos_delta.view(1, 1, -1)
            else:
                r_pos = position_ids[..., -1:] + r_pos_delta.view(1, -1)
            position_ids = torch.cat([position_ids, r_pos], dim=-1)
            response_mask = torch.cat(
                [response_mask, torch.zeros((actual_n, pad_right), dtype=response_mask.dtype)],
                dim=-1,
            )

        min_total = max(128, max(1, prompt_len) + resp_bucket)
        total_seq = _prompt_bucket(min_total)
        if total_seq < 2 * resp_bucket:
            total_seq = 2 * resp_bucket
        pad_left = total_seq - int(input_ids.shape[1])

        if pad_left > 0:
            p_ids = torch.full((actual_n, pad_left), self.pad_token_id, dtype=input_ids.dtype)
            p_msk = torch.zeros((actual_n, pad_left), dtype=attention_mask.dtype)
            if position_ids.dim() == 3:
                p_pos = torch.zeros((actual_n, position_ids.shape[1], pad_left), dtype=position_ids.dtype)
            else:
                p_pos = torch.zeros((actual_n, pad_left), dtype=position_ids.dtype)
            input_ids = torch.cat([p_ids, input_ids], dim=-1)
            attention_mask = torch.cat([p_msk, attention_mask], dim=-1)
            position_ids = torch.cat([p_pos, position_ids], dim=-1)

        dp = self.num_local_cores
        pad_rows = dp - actual_n

        def pad_rows_tensor(t: torch.Tensor, zero_pad: bool = False) -> np.ndarray:
            if pad_rows > 0:
                fill = torch.zeros_like(t[:1]).expand(pad_rows, *t.shape[1:]) if zero_pad else t[:1].expand(pad_rows, *t.shape[1:])
                t = torch.cat([t, fill], dim=0)
            return t.unsqueeze(1).contiguous().numpy()

        arrays = {
            "input_ids": jax.device_put(jnp.asarray(pad_rows_tensor(input_ids.to(torch.int32))), self.dp_sharding),
            "attention_mask": jax.device_put(jnp.asarray(pad_rows_tensor(attention_mask.to(torch.int32))), self.dp_sharding),
            "position_ids": jax.device_put(jnp.asarray(pad_rows_tensor(position_ids.to(torch.int32))), self.dp_sharding),
            "responses": jax.device_put(jnp.asarray(pad_rows_tensor(responses.to(torch.int32))), self.dp_sharding),
            "response_mask": jax.device_put(
                jnp.asarray(pad_rows_tensor(response_mask.to(torch.float32), zero_pad=True)),
                self.dp_sharding,
            ),
        }
        return arrays, actual_n, total_seq, resp_bucket, orig_resp_len

    def _lm_head_spec(self) -> tuple[torch.nn.Module, str, str | None, int, int]:
        lm_head_mod = self.actor_module.get_output_embeddings()
        if lm_head_mod is None:
            raise RuntimeError("Actor model does not expose get_output_embeddings()")
        w_key = next(name for name, p in self.actor_module.named_parameters() if p is lm_head_mod.weight)
        bias_obj = getattr(lm_head_mod, "bias", None)
        b_key = (
            next((name for name, p in self.actor_module.named_parameters() if p is bias_obj), None)
            if bias_obj is not None
            else None
        )
        vocab_size = int(lm_head_mod.weight.shape[0])
        v_pad = ((vocab_size + 127) // 128) * 128
        return lm_head_mod, w_key, b_key, vocab_size, v_pad

    def _get_compiled_scorer(self, total_seq: int, resp_len: int, student_support: bool, teacher_support: bool,
                             need_entropy: bool, need_baseline: bool, has_ref: bool):
        t_arch = self._arch_for_path(self._active_teacher_path)
        r_arch = self._arch_for_path(self._reference_path) if has_ref else t_arch
        key = (
            total_seq, resp_len, student_support, teacher_support, need_entropy,
            need_baseline, has_ref, t_arch["sig"], r_arch["sig"] if has_ref else None,
        )
        cached = self._lru_lookup(self._compiled_scorers, key)
        if cached is not None:
            return cached

        import jax
        import jax.numpy as jnp
        from torchax.interop import jax_view, torch_view

        env = self._torchax_env
        actor_mod = self.actor_module
        lm_head_mod, w_key, b_key, vocab_size, v_pad = self._lm_head_spec()
        t_mod, t_lm_head, t_wk, t_bk, t_bufs_jax = (
            t_arch["mod"], t_arch["lm_head"], t_arch["w_key"], t_arch["b_key"], t_arch["buffers"]
        )
        r_mod, r_lm_head, r_wk, r_bk, r_bufs_jax = (
            r_arch["mod"], r_arch["lm_head"], r_arch["w_key"], r_arch["b_key"], r_arch["buffers"]
        )
        pad_v = v_pad - vocab_size
        temp = float(self.config.rollout.temperature)
        inv_temp = 1.0 / temp
        top_k = int(self.opd_config["top_k"])
        lm_keep = min(total_seq, resp_len + 1)
        blk_tok = 16
        n_blks = resp_len // blk_tok

        def _logits_stats(h_b, w_pad, b_pad, valid_v):
            logits_b = jnp.matmul(
                h_b.astype(jnp.bfloat16),
                jnp.swapaxes(w_pad, 0, 1),
                preferred_element_type=jnp.float32,
            )
            if b_pad is not None:
                logits_b = logits_b + b_pad[None, :]
            logits_b = logits_b * jnp.float32(inv_temp)
            masked_b = jnp.where(valid_v, logits_b, jnp.float32(-1e30)) if pad_v > 0 else logits_b
            max_b = jax.lax.stop_gradient(jnp.max(masked_b, axis=-1, keepdims=True))
            exp_b = jnp.where(valid_v, jnp.exp(masked_b - max_b), jnp.float32(0.0)) if pad_v > 0 else jnp.exp(masked_b - max_b)
            lse_b = jnp.log(jnp.sum(exp_b, axis=-1, keepdims=True)) + max_b
            return masked_b, exp_b, lse_b

        def score_one(s_params, t_params, r_params, buffers, inp_1, msk_1, pos_1, resp_1):
            with env:
                inp_t = torch_view(inp_1).long()
                msk_t = torch_view(msk_1).long()
                pos_t = torch_view(pos_1).long()
                with _bypass_lm_head(lm_head_mod):
                    sp_t = {k: torch_view(v) for k, v in s_params.items()}
                    sbuf_t = {k: torch_view(v) for k, v in buffers.items()}
                    s_out = torch.func.functional_call(
                        actor_mod, (sp_t, sbuf_t), (),
                        dict(input_ids=inp_t, attention_mask=msk_t, position_ids=pos_t,
                             use_cache=False, logits_to_keep=lm_keep, return_dict=True),
                    )
                    h_s = jax_view(s_out.logits[:, -resp_len - 1 : -1, :])[0]

                with _bypass_lm_head(t_lm_head):
                    tp_t = {k: torch_view(v) for k, v in t_params.items()}
                    tbuf_t = {k: torch_view(v) for k, v in t_bufs_jax.items()}
                    t_out = torch.func.functional_call(
                        t_mod, (tp_t, tbuf_t), (),
                        dict(input_ids=inp_t, attention_mask=msk_t, position_ids=pos_t,
                             use_cache=False, logits_to_keep=lm_keep, return_dict=True),
                    )
                    h_t = jax_view(t_out.logits[:, -resp_len - 1 : -1, :])[0]

                if has_ref:
                    with _bypass_lm_head(r_lm_head):
                        rp_t = {k: torch_view(v) for k, v in r_params.items()}
                        rbuf_t = {k: torch_view(v) for k, v in r_bufs_jax.items()}
                        r_out = torch.func.functional_call(
                            r_mod, (rp_t, rbuf_t), (),
                            dict(input_ids=inp_t, attention_mask=msk_t, position_ids=pos_t,
                                 use_cache=False, logits_to_keep=lm_keep, return_dict=True),
                        )
                        h_r = jax_view(r_out.logits[:, -resp_len - 1 : -1, :])[0]
                else:
                    h_r = h_t

            w_s = jnp.pad(s_params[w_key].astype(jnp.bfloat16), ((0, pad_v), (0, 0))) if pad_v > 0 else s_params[w_key].astype(jnp.bfloat16)
            b_s = (jnp.pad(s_params[b_key].astype(jnp.float32), (0, pad_v)) if pad_v > 0 else s_params[b_key].astype(jnp.float32)) if b_key is not None else None
            w_t = jnp.pad(t_params[t_wk].astype(jnp.bfloat16), ((0, pad_v), (0, 0))) if pad_v > 0 else t_params[t_wk].astype(jnp.bfloat16)
            b_t = (jnp.pad(t_params[t_bk].astype(jnp.float32), (0, pad_v)) if pad_v > 0 else t_params[t_bk].astype(jnp.float32)) if t_bk is not None else None
            w_r = (jnp.pad(r_params[r_wk].astype(jnp.bfloat16), ((0, pad_v), (0, 0))) if pad_v > 0 else r_params[r_wk].astype(jnp.bfloat16)) if has_ref else w_t
            b_r = ((jnp.pad(r_params[r_bk].astype(jnp.float32), (0, pad_v)) if pad_v > 0 else r_params[r_bk].astype(jnp.float32)) if r_bk is not None else None) if has_ref else b_t

            hs_blks = h_s.reshape(n_blks, blk_tok, -1)
            ht_blks = h_t.reshape(n_blks, blk_tok, -1)
            hr_blks = h_r.reshape(n_blks, blk_tok, -1)
            tgt_blks = resp_1[0].astype(jnp.int32).reshape(n_blks, blk_tok)

            def _score_blk(carry, xs):
                hs_b, ht_b, hr_b, tgt_b = xs
                valid_v = (jnp.arange(v_pad) < vocab_size)[None, :]
                masked_s, exp_s, lse_s = _logits_stats(hs_b, w_s, b_s, valid_v)
                masked_t, exp_t, lse_t = _logits_stats(ht_b, w_t, b_t, valid_v)

                out_b = {
                    "old_log_probs": jnp.take_along_axis(masked_s, tgt_b[:, None], axis=-1)[:, 0] - lse_s[:, 0],
                    "teacher_log_probs": jnp.take_along_axis(masked_t, tgt_b[:, None], axis=-1)[:, 0] - lse_t[:, 0],
                }
                if student_support:
                    s_top_v, s_top_ids = jax.lax.top_k(masked_s, top_k)
                    s_top_ids = s_top_ids.astype(jnp.int32)
                    out_b["student_topk_ids"] = s_top_ids
                    out_b["old_student_topk_log_probs"] = s_top_v - lse_s
                    out_b["teacher_on_student_topk"] = jnp.take_along_axis(masked_t, s_top_ids, axis=-1) - lse_t
                if teacher_support:
                    t_top_v, t_top_ids = jax.lax.top_k(masked_t, top_k)
                    out_b["teacher_topk_ids"] = t_top_ids.astype(jnp.int32)
                    out_b["teacher_topk_log_probs"] = t_top_v - lse_t
                if need_entropy:
                    p_t = exp_t / jnp.sum(exp_t, axis=-1, keepdims=True)
                    log_q = masked_t - lse_t
                    out_b["teacher_entropy"] = -jnp.sum(jnp.where(valid_v, p_t * log_q, jnp.float32(0.0)), axis=-1)
                if need_baseline:
                    p_s = exp_s / jnp.sum(exp_s, axis=-1, keepdims=True)
                    log_p = masked_s - lse_s
                    log_q = masked_t - lse_t
                    out_b["detached_baseline"] = -jnp.sum(
                        jnp.where(valid_v, p_s * (log_p - log_q), jnp.float32(0.0)),
                        axis=-1,
                    )
                if has_ref:
                    masked_r, _, lse_r = _logits_stats(hr_b, w_r, b_r, valid_v)
                    out_b["reference_log_probs"] = (
                        jnp.take_along_axis(masked_r, tgt_b[:, None], axis=-1)[:, 0] - lse_r[:, 0]
                    )
                return carry, out_b

            _, scanned = jax.lax.scan(_score_blk, jnp.int32(0), (hs_blks, ht_blks, hr_blks, tgt_blks))
            return {k: v.reshape(1, resp_len, *v.shape[2:]) for k, v in scanned.items()}

        ref_in_axis = None if has_ref else None

        @jax.jit
        def compiled_fn(s_params, t_params, r_params, buffers, inp_8, msk_8, pos_8, resp_8):
            return jax.vmap(score_one, in_axes=(None, None, ref_in_axis, None, 0, 0, 0, 0))(
                s_params, t_params, r_params, buffers, inp_8, msk_8, pos_8, resp_8
            )

        return self._lru_store(self._compiled_scorers, key, compiled_fn)

    def _maximum_metrics(self, metrics: dict[str, float]):
        if self._pg is not None and self.world_size > 1 and metrics:
            keys = sorted(metrics)
            vals = torch.tensor([float(metrics[k]) for k in keys], dtype=torch.float64)
            self._gloo_allreduce_max(vals)
            metrics.update(zip(keys, vals.tolist()))

    def _get_ref_sampled_scorer(self, r_sig: Any, total_seq: int, resp_len: int):
        cache = getattr(self, "_compiled_ref_scorers", None)
        if cache is None:
            cache = {}
            self._compiled_ref_scorers = cache
        key = (r_sig, total_seq, resp_len)
        cached = self._lru_lookup(cache, key)
        if cached is not None:
            return cached

        import jax
        import jax.numpy as jnp
        from torchax.interop import jax_view, torch_view

        env = self._torchax_env
        r_arch = self._teacher_arch_by_sig[r_sig]
        r_mod, r_lm_head, r_bufs_jax = r_arch["mod"], r_arch["lm_head"], r_arch["buffers"]
        r_wk, r_bk = r_arch["w_key"], r_arch["b_key"]
        vocab_size, v_pad = r_arch["vocab_size"], r_arch["v_pad"]
        pad_v = v_pad - vocab_size
        inv_temp = 1.0 / float(self.config.rollout.temperature)
        lm_keep = min(total_seq, resp_len + 1)
        blk_tok = 16
        n_blks = resp_len // blk_tok

        def score_ref_one(r_params, inp_1, msk_1, pos_1, resp_1):
            with env, _bypass_lm_head(r_lm_head):
                rp_t = {k: torch_view(v) for k, v in r_params.items()}
                rbuf_t = {k: torch_view(v) for k, v in r_bufs_jax.items()}
                r_out = torch.func.functional_call(
                    r_mod,
                    (rp_t, rbuf_t),
                    (),
                    dict(
                        input_ids=torch_view(inp_1).long(),
                        attention_mask=torch_view(msk_1).long(),
                        position_ids=torch_view(pos_1).long(),
                        use_cache=False,
                        logits_to_keep=lm_keep,
                        return_dict=True,
                    ),
                )
                h_r = jax_view(r_out.logits[:, -resp_len - 1 : -1, :])[0]

            w_r = jnp.pad(r_params[r_wk].astype(jnp.bfloat16), ((0, pad_v), (0, 0))) if pad_v > 0 else r_params[r_wk].astype(jnp.bfloat16)
            b_r = (jnp.pad(r_params[r_bk].astype(jnp.float32), (0, pad_v)) if pad_v > 0 else r_params[r_bk].astype(jnp.float32)) if r_bk is not None else None
            hr_blks = h_r.reshape(n_blks, blk_tok, -1)
            tgt_blks = resp_1[0].astype(jnp.int32).reshape(n_blks, blk_tok)

            def _blk(carry, xs):
                hr_b, tgt_b = xs
                valid_v = (jnp.arange(v_pad) < vocab_size)[None, :] if pad_v > 0 else None
                logits_b = jnp.matmul(hr_b.astype(jnp.bfloat16), jnp.swapaxes(w_r, 0, 1), preferred_element_type=jnp.float32)
                if b_r is not None:
                    logits_b = logits_b + b_r[None, :]
                logits_b = logits_b * jnp.float32(inv_temp)
                masked_r = jnp.where(valid_v, logits_b, jnp.float32(-1e30)) if pad_v > 0 else logits_b
                max_r = jax.lax.stop_gradient(jnp.max(masked_r, axis=-1, keepdims=True))
                exp_r = jnp.where(valid_v, jnp.exp(masked_r - max_r), jnp.float32(0.0)) if pad_v > 0 else jnp.exp(masked_r - max_r)
                lse_r = jnp.log(jnp.sum(exp_r, axis=-1, keepdims=True)) + max_r
                ref_lp = jnp.take_along_axis(masked_r, tgt_b[:, None], axis=-1)[:, 0] - lse_r[:, 0]
                return carry, ref_lp

            _, scanned = jax.lax.scan(_blk, jnp.int32(0), (hr_blks, tgt_blks))
            return scanned.reshape(1, resp_len)

        @jax.jit
        def compiled_fn(r_params, inp_8, msk_8, pos_8, resp_8):
            return jax.vmap(score_ref_one, in_axes=(None, 0, 0, 0, 0))(r_params, inp_8, msk_8, pos_8, resp_8)

        return self._lru_store(cache, key, compiled_fn)

    @register(dispatch_mode=Dispatch.DP_COMPUTE_PROTO)
    def score_batch(self, data: DataProto) -> DataProto:
        import jax

        req = self._checked_requirements()
        self._reference_jax = None
        dp = self.num_local_cores
        s_data, inv_perm = self._sort_dataproto_by_seq_len(data)
        chunk_specs = [self._prepare_dp_chunk(s_data[offset : offset + dp].batch) for offset in range(0, len(s_data), dp)]
        self._prepare_hbm_for_scoring(chunk_specs)

        if self._student_params_jax is None:
            self._student_params_jax = self._replicate_module_params_to_tpu(self.actor_module)
        if self._active_teacher_jax is None and self._active_teacher_path is not None:
            self._active_teacher_jax = self._put_cpu_params_to_tpu(self._teacher_cpu_cache[self._active_teacher_path])

        student_support = bool(req & {"student_on_student_topk", "old_student_topk_log_probs", "teacher_on_student_topk", "student_topk_ids"})
        teacher_support = bool(req & {"student_on_teacher_topk", "teacher_topk_log_probs", "teacher_topk_ids"})
        need_entropy = "teacher_entropy" in req
        need_baseline = "detached_baseline" in req
        has_ref = ("reference_log_probs" in req) and (self._reference_path is not None) and (self._reference_path != self._active_teacher_path)
        same_ref = ("reference_log_probs" in req) and (self._reference_path is not None) and (self._reference_path == self._active_teacher_path)

        collected: dict[str, list[torch.Tensor]] = {}
        started = time.perf_counter()

        for arrays, actual_n, total_seq, resp_len, orig_resp_len in chunk_specs:
            def _exec_scorer(arrays=arrays, total_seq=total_seq, resp_len=resp_len):
                scorer = self._get_compiled_scorer(
                    total_seq, resp_len, student_support, teacher_support, need_entropy, need_baseline, False
                )
                res = scorer(
                    self._student_params_jax,
                    self._active_teacher_jax,
                    self._active_teacher_jax,
                    self._student_buffers_jax,
                    arrays["input_ids"],
                    arrays["attention_mask"],
                    arrays["position_ids"],
                    arrays["responses"],
                )
                jax.block_until_ready(res["old_log_probs"])
                return res

            out_jax = self._call_with_hbm_oom_retry(_exec_scorer)
            for k, arr in out_jax.items():
                np_arr = np.asarray(arr)[:actual_n, 0, :orig_resp_len]
                t_val = torch.from_numpy(np_arr.copy())
                if k.endswith("_ids"):
                    t_val = t_val.long()
                collected.setdefault(k, []).append(t_val)
            self._delete_jax_arrays(out_jax, self._protected_array_ids(self._active_teacher_jax))
            del out_jax
            if same_ref:
                collected.setdefault("reference_log_probs", []).append(collected["teacher_log_probs"][-1].clone())

        st_elapsed = time.perf_counter() - started
        ref_elapsed = 0.0
        if has_ref:
            ref_start = time.perf_counter()
            old_t = self._active_teacher_jax
            self._active_teacher_jax = None
            self._delete_jax_arrays(old_t, self._protected_array_ids())
            del old_t
            r_arch = self._arch_for_path(self._reference_path)
            r_params = self._put_cpu_params_to_tpu(self._teacher_cpu_cache[self._reference_path])
            try:
                for arrays, actual_n, total_seq, resp_len, orig_resp_len in chunk_specs:
                    def _exec_ref(arrays=arrays, total_seq=total_seq, resp_len=resp_len):
                        ref_fn = self._get_ref_sampled_scorer(r_arch["sig"], total_seq, resp_len)
                        res = ref_fn(
                            r_params,
                            arrays["input_ids"],
                            arrays["attention_mask"],
                            arrays["position_ids"],
                            arrays["responses"],
                        )
                        jax.block_until_ready(res)
                        return res

                    ref_jax = self._call_with_hbm_oom_retry(_exec_ref)
                    np_ref = np.asarray(ref_jax)[:actual_n, 0, :orig_resp_len]
                    collected.setdefault("reference_log_probs", []).append(torch.from_numpy(np_ref.copy()))
                    self._delete_jax_arrays(ref_jax, self._protected_array_ids(r_params))
                    del ref_jax
            finally:
                self._delete_jax_arrays(r_params, self._protected_array_ids())
                del r_params
            ref_elapsed = time.perf_counter() - ref_start

        self._delete_jax_arrays([cs[0] for cs in chunk_specs], self._protected_array_ids(self._active_teacher_jax))
        chunk_specs.clear()

        times = {
            "time/student_scoring": st_elapsed * 0.5,
            "time/teacher_scoring": st_elapsed * 0.5,
            "time/reference_scoring": ref_elapsed,
        }
        self._maximum_metrics(times)
        return DataProto.from_dict(
            tensors={k: torch.cat(v, dim=0)[inv_perm] for k, v in collected.items()},
            meta_info={"scoring_metrics": times},
        )

    def _get_teacher_backbone_fn(self, t_sig: Any, total_seq: int, resp_len: int):
        cache = getattr(self, "_compiled_teacher_backbones", None)
        if cache is None:
            cache = {}
            self._compiled_teacher_backbones = cache
        key = (t_sig, total_seq, resp_len)
        cached = self._lru_lookup(cache, key)
        if cached is not None:
            return cached

        import jax
        from torchax.interop import jax_view, torch_view

        env = self._torchax_env
        t_arch = self._teacher_arch_by_sig[t_sig]
        t_mod, t_lm_head, t_bufs_jax = t_arch["mod"], t_arch["lm_head"], t_arch["buffers"]
        lm_keep = min(total_seq, resp_len + 1)

        def forward_one(t_params, inp_1, msk_1, pos_1):
            with env, _bypass_lm_head(t_lm_head):
                tp_t = {k: torch_view(v) for k, v in t_params.items()}
                tbuf_t = {k: torch_view(v) for k, v in t_bufs_jax.items()}
                t_out = torch.func.functional_call(
                    t_mod,
                    (tp_t, tbuf_t),
                    (),
                    dict(
                        input_ids=torch_view(inp_1).long(),
                        attention_mask=torch_view(msk_1).long(),
                        position_ids=torch_view(pos_1).long(),
                        use_cache=False,
                        logits_to_keep=lm_keep,
                        return_dict=True,
                    ),
                )
                return jax.lax.stop_gradient(jax_view(t_out.logits[:, -resp_len - 1 : -1, :]))

        @jax.jit
        def compiled_fn(t_params, inp_8, msk_8, pos_8):
            return jax.vmap(forward_one, in_axes=(None, 0, 0, 0))(t_params, inp_8, msk_8, pos_8)

        return self._lru_store(cache, key, compiled_fn)

    def _get_compiled_grad_fn(self, total_seq: int, resp_len: int, extra_keys: tuple[str, ...]):
        req = self._checked_requirements()
        full_dist = bool(req & {"student_full_log_probs", "teacher_full_log_probs"})
        need_t_full = "teacher_full_log_probs" in req
        t_arch = self._arch_for_path(self._active_teacher_path)
        method_opts = tuple(sorted(self.method.config.as_dict().items()))
        key = (total_seq, resp_len, extra_keys, full_dist, self.method.name, method_opts, t_arch["sig"] if (full_dist and need_t_full) else None)
        cached = self._lru_lookup(self._compiled_grad_fns, key)
        if cached is not None:
            return cached

        import jax
        import jax.numpy as jnp
        from torchax.interop import jax_view, torch_view

        env = self._torchax_env
        actor_mod = self.actor_module
        lm_head_mod, w_key, b_key, vocab_size, v_pad = self._lm_head_spec()
        t_mod, t_lm_head, t_wk, t_bk, t_bufs_jax = (
            t_arch["mod"], t_arch["lm_head"], t_arch["w_key"], t_arch["b_key"], t_arch["buffers"]
        )
        pad_v = v_pad - vocab_size
        method = self.method
        temp = float(self.config.rollout.temperature)
        inv_temp = 1.0 / temp
        need_t_topk = "student_on_teacher_topk" in req
        need_s_topk = "student_on_student_topk" in req
        lm_keep = min(total_seq, resp_len + 1)
        blk_tok = 16
        n_blks = resp_len // blk_tok

        def _logits_stats(h_b, w_pad, b_pad, valid_v):
            logits_b = jnp.matmul(
                h_b.astype(jnp.bfloat16),
                jnp.swapaxes(w_pad, 0, 1),
                preferred_element_type=jnp.float32,
            )
            if b_pad is not None:
                logits_b = logits_b + b_pad[None, :]
            logits_b = logits_b * jnp.float32(inv_temp)
            masked_b = jnp.where(valid_v, logits_b, jnp.float32(-1e30)) if pad_v > 0 else logits_b
            max_b = jax.lax.stop_gradient(jnp.max(masked_b, axis=-1, keepdims=True))
            exp_b = jnp.where(valid_v, jnp.exp(masked_b - max_b), jnp.float32(0.0)) if pad_v > 0 else jnp.exp(masked_b - max_b)
            lse_b = jnp.log(jnp.sum(exp_b, axis=-1, keepdims=True)) + max_b
            return masked_b, exp_b, lse_b

        def seq_loss(s_params, t_params, buffers, inp_1, msk_1, pos_1, resp_1, rmask_1, ht_1, extra_1):
            with env:
                inp_t = torch_view(inp_1).long()
                msk_t = torch_view(msk_1).long()
                pos_t = torch_view(pos_1).long()
                with _bypass_lm_head(lm_head_mod):
                    sp_t = {k: torch_view(v) for k, v in s_params.items()}
                    sbuf_t = {k: torch_view(v) for k, v in buffers.items()}
                    s_out = torch.func.functional_call(
                        actor_mod, (sp_t, sbuf_t), (),
                        dict(input_ids=inp_t, attention_mask=msk_t, position_ids=pos_t,
                             use_cache=False, logits_to_keep=lm_keep, return_dict=True),
                    )
                    h_s = jax_view(s_out.logits[:, -resp_len - 1 : -1, :])[0]

            h_t = jax.lax.stop_gradient(ht_1[0]) if (full_dist and need_t_full) else h_s

            w_s = jnp.pad(s_params[w_key].astype(jnp.bfloat16), ((0, pad_v), (0, 0))) if pad_v > 0 else s_params[w_key].astype(jnp.bfloat16)
            b_s = (jnp.pad(s_params[b_key].astype(jnp.float32), (0, pad_v)) if pad_v > 0 else s_params[b_key].astype(jnp.float32)) if b_key is not None else None
            hs_blks = h_s.reshape(n_blks, blk_tok, -1)
            tgt_blks = resp_1[0].astype(jnp.int32).reshape(n_blks, blk_tok)

            if full_dist:
                w_t = (
                    jax.lax.stop_gradient(jnp.pad(t_params[t_wk].astype(jnp.bfloat16), ((0, pad_v), (0, 0))) if pad_v > 0 else t_params[t_wk].astype(jnp.bfloat16))
                    if need_t_full
                    else w_s
                )
                b_t = (
                    jax.lax.stop_gradient(jnp.pad(t_params[t_bk].astype(jnp.float32), (0, pad_v)) if pad_v > 0 else t_params[t_bk].astype(jnp.float32))
                    if (need_t_full and t_bk is not None)
                    else None
                )
                ht_blks = h_t.reshape(n_blks, blk_tok, -1)
                rmask_blks = rmask_1[0].astype(jnp.float32).reshape(n_blks, blk_tok)
                ex_blks = {k: v[0].reshape(n_blks, blk_tok, *v.shape[2:]) for k, v in extra_1.items()}

                @jax.checkpoint
                def _full_blk(acc_loss, xs):
                    hs_b, ht_b, tgt_b, rmk_b, ex_b = xs
                    valid_v = (jnp.arange(v_pad) < vocab_size)[None, :] if pad_v > 0 else None
                    masked_s, _, lse_s = _logits_stats(hs_b, w_s, b_s, valid_v)
                    p_pad = jnp.where(valid_v, masked_s - lse_s, jnp.float32(-1000.0)) if pad_v > 0 else (masked_s - lse_s)
                    sampled_s = jnp.take_along_axis(masked_s, tgt_b[:, None], axis=-1)[:, 0] - lse_s[:, 0]
                    if need_t_full:
                        masked_t, _, lse_t = _logits_stats(ht_b, w_t, b_t, valid_v)
                        q_pad = jax.lax.stop_gradient(
                            jnp.where(valid_v, masked_t - lse_t, jnp.float32(-1000.0)) if pad_v > 0 else (masked_t - lse_t)
                        )
                        sampled_t = jax.lax.stop_gradient(
                            jnp.take_along_axis(masked_t, tgt_b[:, None], axis=-1)[:, 0] - lse_t[:, 0]
                        )
                    else:
                        q_pad = None
                        sampled_t = None

                    with env:
                        p_t = torch_view(p_pad[None, :, :]).float()
                        q_t = torch_view(q_pad[None, :, :]).float() if q_pad is not None else None
                        samp_t = torch_view(sampled_s[None, :]).float()
                        rm_t = torch_view(rmk_b[None, :]).float()
                        vals = {
                            k: (torch_view(v[None, ...]).long() if k.endswith("_ids") else torch_view(v[None, ...]).float())
                            for k, v in ex_b.items()
                        }
                        vals.setdefault("old_log_probs", samp_t.detach())
                        if sampled_t is not None:
                            vals.setdefault("teacher_log_probs", torch_view(sampled_t[None, :]).float())
                        vals.update(
                            student_log_probs=samp_t,
                            student_full_log_probs=p_t,
                            teacher_full_log_probs=q_t,
                            mask=rm_t.bool(),
                        )
                        if need_t_topk:
                            vals["student_on_teacher_topk"] = p_t.gather(-1, vals["teacher_topk_ids"])
                        if need_s_topk:
                            vals["student_on_student_topk"] = p_t.gather(-1, vals["student_topk_ids"])
                        blk_loss = (method.loss(DistillationBatch(**vals)).token_loss * rm_t).sum()
                    return acc_loss + jax_view(blk_loss).astype(jnp.float32), None

                total_j, _ = jax.lax.scan(_full_blk, jnp.float32(0.0), (hs_blks, ht_blks, tgt_blks, rmask_blks, ex_blks))
                return total_j, total_j

            t_ids_blks = (
                extra_1["teacher_topk_ids"][0].astype(jnp.int32).reshape(n_blks, blk_tok, -1)
                if need_t_topk
                else jnp.zeros((n_blks, blk_tok, 1), dtype=jnp.int32)
            )
            s_ids_blks = (
                extra_1["student_topk_ids"][0].astype(jnp.int32).reshape(n_blks, blk_tok, -1)
                if need_s_topk
                else jnp.zeros((n_blks, blk_tok, 1), dtype=jnp.int32)
            )

            @jax.checkpoint
            def _feat_blk(carry, xs):
                hs_b, tgt_b, tid_b, sid_b = xs
                valid_v = (jnp.arange(v_pad) < vocab_size)[None, :] if pad_v > 0 else None
                masked_s, _, lse_s = _logits_stats(hs_b, w_s, b_s, valid_v)
                feat_b = {
                    "student_log_probs": jnp.take_along_axis(masked_s, tgt_b[:, None], axis=-1)[:, 0] - lse_s[:, 0],
                }
                if need_t_topk:
                    feat_b["student_on_teacher_topk"] = jnp.take_along_axis(masked_s, tid_b, axis=-1) - lse_s
                if need_s_topk:
                    feat_b["student_on_student_topk"] = jnp.take_along_axis(masked_s, sid_b, axis=-1) - lse_s
                return carry, feat_b

            _, feat_scanned = jax.lax.scan(_feat_blk, jnp.int32(0), (hs_blks, tgt_blks, t_ids_blks, s_ids_blks))

            with env:
                rmask_t = torch_view(rmask_1).float()
                ex_t = {
                    k: (torch_view(v).long() if k.endswith("_ids") else torch_view(v).float())
                    for k, v in extra_1.items()
                }
                current = {
                    k: torch_view(v.reshape(1, resp_len, *v.shape[2:])).float()
                    for k, v in feat_scanned.items()
                }
                vals = dict(ex_t)
                vals.update(current, mask=rmask_t.bool())
                tok_loss = method.loss(DistillationBatch(**vals)).token_loss * rmask_t
                total = tok_loss.sum()
                return jax_view(total), jax_view(total)

        import functools
        grad_one = jax.value_and_grad(seq_loss, has_aux=True)
        s_out_shardings = {name: self._param_sharding(shape) for name, shape in self._student_arch_sig}

        @functools.partial(jax.jit, out_shardings=(self.rep_sharding, s_out_shardings))
        def compiled_grad(s_params, t_params, buffers, inp_8, msk_8, pos_8, resp_8, rmask_8, ht_8, extra_8):
            (losses, _), grads = jax.vmap(
                grad_one, in_axes=(None, None, None, 0, 0, 0, 0, 0, 0, 0)
            )(s_params, t_params, buffers, inp_8, msk_8, pos_8, resp_8, rmask_8, ht_8, extra_8)
            return jnp.sum(losses), jax.tree_util.tree_map(lambda g: jnp.sum(g, axis=0), grads)

        return self._lru_store(self._compiled_grad_fns, key, compiled_grad)

    @register(dispatch_mode=Dispatch.DP_COMPUTE_PROTO)
    def update_opd(self, data: DataProto) -> DataProto:
        import jax
        import jax.numpy as jnp

        valid_fields = {field.name for field in fields(DistillationBatch)} - {"mask", "student_log_probs", "student_on_teacher_topk", "student_on_student_topk", "student_full_log_probs", "teacher_full_log_probs"}
        count_t = torch.tensor([float(data.batch["response_mask"].sum().item())], dtype=torch.float64)
        self._gloo_allreduce_sum(count_t)
        global_tokens = count_t.item()
        if global_tokens <= 0:
            raise ValueError("Cannot update from a batch without generated tokens")

        data, _ = self._sort_dataproto_by_seq_len(data)
        dp = self.num_local_cores
        req = self._checked_requirements()
        need_t_in_update = bool(req & {"student_full_log_probs", "teacher_full_log_probs"}) and ("teacher_full_log_probs" in req)
        precomputed_ht: dict[int, np.ndarray] = {}
        t_for_update: dict[str, Any] = {}
        if need_t_in_update:
            if self._active_teacher_jax is None and self._active_teacher_path is not None:
                self._active_teacher_jax = self._put_cpu_params_to_tpu(self._teacher_cpu_cache[self._active_teacher_path])
            t_arch = self._arch_for_path(self._active_teacher_path)
            for offset in range(0, len(data), dp):
                chunk_td = data[offset : offset + dp].batch
                arrays, _, total_seq, resp_len, _ = self._prepare_dp_chunk(chunk_td)

                def _exec_tb(arrays=arrays, total_seq=total_seq, resp_len=resp_len):
                    tb_fn = self._get_teacher_backbone_fn(t_arch["sig"], total_seq, resp_len)
                    res = tb_fn(self._active_teacher_jax, arrays["input_ids"], arrays["attention_mask"], arrays["position_ids"])
                    jax.block_until_ready(res)
                    return res

                ht_jax = self._call_with_hbm_oom_retry(_exec_tb)
                precomputed_ht[offset] = np.asarray(ht_jax.astype(jnp.bfloat16).view(jnp.uint16)).copy()
                self._delete_jax_arrays((ht_jax, arrays), self._protected_array_ids(self._active_teacher_jax))
                del ht_jax, arrays
            t_for_update = {t_arch["w_key"]: self._active_teacher_jax[t_arch["w_key"]]}
            if t_arch["b_key"] is not None:
                t_for_update[t_arch["b_key"]] = self._active_teacher_jax[t_arch["b_key"]]

        # Release teacher/reference weights from TPU HBM before student backward XLA compilation & execution.
        old_t, old_r = self._active_teacher_jax, self._reference_jax
        self._active_teacher_jax = None
        self._reference_jax = None
        keep_before_upd = self._protected_array_ids(t_for_update)
        self._delete_jax_arrays(old_t, keep_before_upd)
        self._delete_jax_arrays(old_r, keep_before_upd)
        del old_t, old_r

        extra_keys = tuple(sorted(k for k in valid_fields if k in data.batch.keys()))
        started = time.perf_counter()
        init_f32, add_f32 = self._get_grad_accum_fns()

        accum_grads_jax: dict[str, Any] | None = None
        local_loss_sum = 0.0

        for offset in range(0, len(data), dp):
            chunk_td = data[offset : offset + dp].batch
            arrays, actual_n, total_seq, resp_len, orig_resp_len = self._prepare_dp_chunk(chunk_td)
            pad_right = resp_len - orig_resp_len
            pad_rows = dp - actual_n
            extra_8 = {}
            for k in extra_keys:
                t = chunk_td[k]
                if pad_right > 0:
                    r_fill = torch.zeros((t.shape[0], pad_right, *t.shape[2:]), dtype=t.dtype, device=t.device)
                    t = torch.cat([t, r_fill], dim=1)
                if pad_rows > 0:
                    fill = torch.zeros_like(t[:1]).expand(pad_rows, *t.shape[1:])
                    t = torch.cat([t, fill], dim=0)
                t_np = (t.to(torch.int32) if k.endswith("_ids") else t.to(torch.float32)).unsqueeze(1).contiguous().numpy()
                extra_8[k] = jax.device_put(jnp.asarray(t_np), self.dp_sharding)

            if need_t_in_update:
                ht_8 = jax.device_put(jnp.asarray(precomputed_ht.pop(offset)).view(jnp.bfloat16), self.dp_sharding)
            else:
                ht_8 = jax.device_put(jnp.zeros((dp, 1, 1, 1), dtype=jnp.bfloat16), self.dp_sharding)

            if self._student_params_jax is None:
                self._student_params_jax = self._replicate_module_params_to_tpu(self.actor_module)

            def _exec_grad(arrays=arrays, ht_8=ht_8, extra_8=extra_8, total_seq=total_seq, resp_len=resp_len):
                grad_fn = self._get_compiled_grad_fn(total_seq, resp_len, extra_keys)
                loss_j, grads_j = grad_fn(
                    self._student_params_jax,
                    t_for_update,
                    self._student_buffers_jax,
                    arrays["input_ids"],
                    arrays["attention_mask"],
                    arrays["position_ids"],
                    arrays["responses"],
                    arrays["response_mask"],
                    ht_8,
                    extra_8,
                )
                jax.block_until_ready(loss_j)
                return loss_j, grads_j

            c_loss, c_grads = self._call_with_hbm_oom_retry(_exec_grad)
            c_loss_val = float(c_loss)
            if not np.isfinite(c_loss_val):
                raise FloatingPointError("Non-finite OPD token loss on TPU")
            local_loss_sum += c_loss_val

            if accum_grads_jax is None:
                accum_grads_jax = init_f32(c_grads)
            else:
                accum_grads_jax = add_f32(accum_grads_jax, c_grads)
            jax.block_until_ready(next(iter(accum_grads_jax.values())))
            self._delete_jax_arrays(
                (c_loss, arrays, ht_8, extra_8),
                self._protected_array_ids(accum_grads_jax, t_for_update),
            )
            del c_loss, c_grads, arrays, ht_8, extra_8

        if t_for_update:
            self._delete_jax_arrays(t_for_update, self._protected_array_ids(accum_grads_jax))
            t_for_update.clear()
        assert accum_grads_jax is not None
        accum_grads = self._finalize_accum_grads_to_f32_np(accum_grads_jax)
        del accum_grads_jax

        self.actor_optimizer.zero_grad(set_to_none=True)
        param_list = []
        flat_views = []
        for name, param in self.actor_module.named_parameters():
            param.grad = torch.from_numpy(accum_grads[name])
            param_list.append(param)
            flat_views.append(param.grad.view(-1))

        if self._pg is not None and self.world_size > 1:
            flat_buf = torch.cat(flat_views)
            self._gloo_allreduce_sum(flat_buf)
            cursor = 0
            for param in param_list:
                n = param.numel()
                param.grad.copy_(flat_buf[cursor : cursor + n].view_as(param) / global_tokens)
                cursor += n
            del flat_buf
        else:
            for param in param_list:
                param.grad.div_(global_tokens)

        grad_norm = torch.nn.utils.clip_grad_norm_(self.actor_module.parameters(), float(self.config.actor.grad_clip))
        if not torch.isfinite(grad_norm):
            self.actor_optimizer.zero_grad(set_to_none=True)
            raise FloatingPointError("Non-finite OPD gradient on TPU; optimizer was not stepped")

        self.actor_optimizer.step()
        self.actor_lr_scheduler.step()
        optimizer_steps = [
            int(s["step"].item()) if isinstance(s["step"], torch.Tensor) else int(s["step"])
            for s in self.actor_optimizer.state.values()
            if "step" in s
        ]
        self.actor_optimizer.zero_grad(set_to_none=True)

        sync_seconds = self._sync_student_to_tpu_and_vllm()

        loss_tensor = torch.tensor([local_loss_sum], dtype=torch.float64)
        self._gloo_allreduce_sum(loss_tensor)

        cost_metrics = {
            "time/update": time.perf_counter() - started,
            "time/teacher_in_update": 0.0,
            "time/weight_sync": sync_seconds,
            "peak_gpu_memory_gb": 0.0,
        }
        self._maximum_metrics(cost_metrics)
        metrics = {
            "loss": float(loss_tensor.item() / global_tokens),
            "grad_norm": float(grad_norm.item()),
            "valid_tokens": float(global_tokens),
            "optimizer_updates": 1,
            "optimizer_step": max(optimizer_steps) if optimizer_steps else 0,
            "lr": float(self.actor_lr_scheduler.get_last_lr()[0]),
            **cost_metrics,
        }
        return DataProto(meta_info={"metrics": metrics})

    @register(dispatch_mode=Dispatch.ONE_TO_ALL)
    def save_checkpoint(self, local_path: str, hdfs_path: str = None, global_step: int = 0, max_ckpt_to_keep=None):
        from safetensors.torch import save as save_safetensors_bytes, save_file
        from transformers import GenerationConfig

        if local_path is None:
            return
        out_dir = Path(local_path)
        if self.rank == 0:
            out_dir.mkdir(parents=True, exist_ok=True)
        self._gloo_barrier()

        # Partition parameter & optimizer state dicts across world_size shards so
        # multi-host checkpointing avoids redundant full copies while matching prune_checkpoints.
        full_model_sd = self.actor_module.state_dict()
        model_keys = sorted(full_model_sd.keys())
        my_model_keys = model_keys[self.rank :: self.world_size]
        my_model_shard = {k: full_model_sd[k].detach().cpu() for k in my_model_keys}

        full_optim_sd = self.actor_optimizer.state_dict()
        all_state_ids = sorted(full_optim_sd["state"].keys())
        my_state_ids = set(all_state_ids[self.rank :: self.world_size])
        my_optim_shard = {
            "param_groups": full_optim_sd["param_groups"] if self.rank == 0 else [],
            "state": {pid: full_optim_sd["state"][pid] for pid in all_state_ids if pid in my_state_ids},
        }
        extra_sd = {
            "lr_scheduler": self.actor_lr_scheduler.state_dict(),
            "rng": {
                "python": random.getstate(),
                "numpy": np.random.get_state(),
                "torch": torch.get_rng_state(),
            },
        }

        _save_large_file_zero_fuse(
            lambda p: torch.save(my_model_shard, p),
            out_dir / f"model_world_size_{self.world_size}_rank_{self.rank}.pt",
        )
        del my_model_shard
        _save_large_file_zero_fuse(
            lambda p: torch.save(my_optim_shard, p),
            out_dir / f"optim_world_size_{self.world_size}_rank_{self.rank}.pt",
        )
        del my_optim_shard
        _save_large_file_zero_fuse(
            lambda p: torch.save(extra_sd, p),
            out_dir / f"extra_state_world_size_{self.world_size}_rank_{self.rank}.pt",
        )

        if self.rank == 0:
            model_cfg = self.actor_module.config
            if self.actor_module.can_generate():
                gen_cfg = getattr(self.actor_module, "generation_config", None) or GenerationConfig.from_model_config(model_cfg)
                gen_cfg.save_pretrained(str(out_dir))
            model_cfg.save_pretrained(str(out_dir))
            self.tokenizer.save_pretrained(str(out_dir))

            if "hf_model" in self.config.actor.checkpoint.get("contents", ["model", "optimizer", "extra", "hf_model"]):
                hf_dir = out_dir / "huggingface"
                hf_dir.mkdir(parents=True, exist_ok=True)
                export_sd = {
                    k: v.detach().to(dtype=self._checkpoint_dtypes.get(k, torch.bfloat16), device="cpu").contiguous()
                    for k, v in full_model_sd.items()
                }
                _save_large_file_zero_fuse(
                    lambda p: save_file(export_sd, str(p)),
                    hf_dir / "model.safetensors",
                    bytes_fn=lambda: save_safetensors_bytes(export_sd),
                )
                del export_sd
                model_cfg.save_pretrained(str(hf_dir))
                if self.actor_module.can_generate():
                    gen_cfg = getattr(self.actor_module, "generation_config", None) or GenerationConfig.from_model_config(model_cfg)
                    gen_cfg.save_pretrained(str(hf_dir))
                self.tokenizer.save_pretrained(str(hf_dir))
                for extra_file in ("chat_template.jinja",):
                    src_f = Path(self._model_path) / extra_file
                    if src_f.is_file() and not (hf_dir / extra_file).exists():
                        shutil.copy2(src_f, hf_dir / extra_file)

        self._gloo_barrier()

    @register(dispatch_mode=Dispatch.ONE_TO_ALL)
    def load_checkpoint(self, local_path: str, hdfs_path: str = None, del_local_after_load: bool = False):
        if local_path is None:
            return
        in_dir = Path(local_path)
        merged_model = {}
        merged_optim_state = {}
        param_groups = None
        for r in range(self.world_size):
            m_part = _torch_load_zero_fuse(in_dir / f"model_world_size_{self.world_size}_rank_{r}.pt")
            merged_model.update(m_part)
            del m_part
            o_part = _torch_load_zero_fuse(in_dir / f"optim_world_size_{self.world_size}_rank_{r}.pt")
            if o_part.get("param_groups"):
                param_groups = o_part["param_groups"]
            merged_optim_state.update(o_part.get("state", {}))
            del o_part

        extra = _torch_load_zero_fuse(in_dir / f"extra_state_world_size_{self.world_size}_rank_{self.rank}.pt")
        self.actor_module.load_state_dict(merged_model)
        if param_groups is not None:
            self.actor_optimizer.load_state_dict({"param_groups": param_groups, "state": merged_optim_state})
        if extra.get("lr_scheduler") is not None:
            self.actor_lr_scheduler.load_state_dict(extra["lr_scheduler"])
        rng = extra.get("rng")
        if isinstance(rng, dict):
            if "python" in rng:
                random.setstate(rng["python"])
            if "numpy" in rng:
                np.random.set_state(rng["numpy"])
            if "torch" in rng:
                torch.set_rng_state(rng["torch"])

        self._sync_student_to_tpu_and_vllm()
        self._gloo_barrier()


class TPUNativeMOPDWorker(TPUOPDWorker):
    """Multi-teacher native MOPD worker (mopd_router, trust_mopd, latent_mopd) on TPU."""

    @register(dispatch_mode=Dispatch.ONE_TO_ALL)
    def init_model(self):
        from opd.scoring.representations import decoder_backbone

        if not self.config.opd.get("native_mopd"):
            raise ValueError("Native MOPD methods must use scripts/mopd_tpu.sh train with explicit routes")
        super().init_model()
        self.native = self.opd_config["native_mopd"]
        self.pool_paths = [str(Path(p).resolve()) for p in self.native["teacher_pool"]]
        self.teacher_updates = {path: 0 for path in self.pool_paths}
        self.scales: torch.Tensor | None = None
        self._calibration_sum: torch.Tensor | None = None
        self._calibration_count: torch.Tensor | None = None
        self._ridge_xx: torch.Tensor | None = None
        self._ridge_xy: torch.Tensor | None = None
        self.projector: torch.nn.Linear | None = None
        self.projector_optimizer: torch.optim.AdamW | None = None
        self._compiled_student_topk_scorers: dict[tuple, Any] = {}
        self._compiled_query_scorers: dict[tuple, Any] = {}
        self._compiled_hidden_extractors: dict[tuple, Any] = {}
        self._compiled_latent_grad_fns: dict[tuple, Any] = {}
        self.prepared = self.method.name != "trust_mopd"

        if self.method.name in POOL_METHODS:
            for path in self.pool_paths:
                self._ensure_teacher_cached(path)
            ref = str(Path(self.native["reference"]).resolve())
            self._reference_path = ref
            self._ensure_teacher_cached(ref)

        if self.method.name == "latent_mopd":
            self.latent = self.method.latent_settings
            s_bb = decoder_backbone(self.actor_module)
            s_arch = self._teacher_arch_by_sig[self._student_arch_sig]
            t_arch = self._arch_for_path(self._active_teacher_path)
            ds, s_depth = int(s_bb.config.hidden_size), len(s_bb.layers)
            dt, t_depth = int(t_arch["hidden_size"]), int(t_arch["num_layers"])
            if dt <= 0 or t_depth <= 0:
                raise ValueError("Latent-MOPD requires a decoder teacher with layers, embed_tokens and final norm")
            self._latent_teacher_width = dt
            if self.method.config.get("regime") == "same_family":
                if ds != dt or s_depth != t_depth:
                    raise ValueError(
                        "same_family Latent-MOPD requires equal hidden widths and decoder depths; use regime=cross_family"
                    )
            else:
                self.projector = torch.nn.Linear(ds, dt, bias=False, dtype=torch.float32)
                group = self.actor_optimizer.param_groups[0]
                self.projector_optimizer = torch.optim.AdamW(
                    self.projector.parameters(),
                    lr=float(group["lr"]),
                    betas=tuple(group.get("betas", (0.9, 0.999))),
                    eps=float(group.get("eps", 1e-8)),
                    weight_decay=float(group.get("weight_decay", 0.0)),
                )
                self.prepared = False
            if self.latent["layers"] > min(s_depth, t_depth):
                raise ValueError("Requested latent layer count exceeds model depth")

    @register(dispatch_mode=Dispatch.ONE_TO_ALL)
    def select_domain(self, teacher_path, response_length, prompt_length, seed):
        path = str(Path(teacher_path).resolve())
        if path not in self.pool_paths:
            raise ValueError("Active teacher is not in the configured pool")
        result = super().select_domain(path, response_length, prompt_length, seed)
        if self.method.name == "latent_mopd":
            s_arch = self._teacher_arch_by_sig[self._student_arch_sig]
            t_arch = self._arch_for_path(path)
            if t_arch["hidden_size"] != self._latent_teacher_width:
                raise ValueError("Latent-MOPD's shared projector requires one teacher hidden width")
            if self.method.config.get("regime") == "same_family" and t_arch["num_layers"] != s_arch["num_layers"]:
                raise ValueError("same_family Latent-MOPD requires equal decoder depths")
            if self.latent["layers"] > min(s_arch["num_layers"], t_arch["num_layers"]):
                raise ValueError("Requested latent layer count exceeds model depth")
        return result

    def _tpu_reward_scale(self, rewards: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        valid = rewards[mask.bool()].double()
        statistics = torch.stack([valid.sum(), valid.square().sum(), valid.new_tensor(valid.numel())])
        self._gloo_allreduce_sum(statistics)
        total, squares, count = statistics.unbind()
        if count < 2:
            return rewards.new_tensor(1.0)
        variance = ((squares - total.square() / count) / (count - 1)).clamp_min(0)
        return variance.sqrt().clamp_min(1e-6).to(rewards.dtype)

    def _get_student_topk_scorer(self, total_seq: int, resp_len: int):
        key = (total_seq, resp_len)
        cached = self._lru_lookup(self._compiled_student_topk_scorers, key)
        if cached is not None:
            return cached

        import jax
        import jax.numpy as jnp
        from torchax.interop import jax_view, torch_view

        env = self._torchax_env
        s_arch = self._teacher_arch_by_sig[self._student_arch_sig]
        s_mod = s_arch["mod"]
        lm_head_mod = s_arch["lm_head"]
        w_key, b_key = s_arch["w_key"], s_arch["b_key"]
        vocab_size, v_pad = s_arch["vocab_size"], s_arch["v_pad"]
        pad_v = v_pad - vocab_size
        inv_temp = 1.0 / float(self.config.rollout.temperature)
        top_k = int(self.opd_config["top_k"])
        lm_keep = min(total_seq, resp_len + 1)
        blk_tok = 16
        n_blks = resp_len // blk_tok

        def score_student_one(s_params, s_bufs, inp_1, msk_1, pos_1, resp_1):
            with env, _bypass_lm_head(lm_head_mod):
                sp_t = {k: torch_view(v) for k, v in s_params.items()}
                buf_t = {k: torch_view(v) for k, v in s_bufs.items()}
                s_out = torch.func.functional_call(
                    s_mod,
                    (sp_t, buf_t),
                    (),
                    dict(
                        input_ids=torch_view(inp_1).long(),
                        attention_mask=torch_view(msk_1).long(),
                        position_ids=torch_view(pos_1).long(),
                        use_cache=False,
                        logits_to_keep=lm_keep,
                        return_dict=True,
                    ),
                )
                h_s = jax_view(s_out.logits[:, -resp_len - 1 : -1, :])[0]

            w_s = jnp.pad(s_params[w_key].astype(jnp.bfloat16), ((0, pad_v), (0, 0))) if pad_v > 0 else s_params[w_key].astype(jnp.bfloat16)
            b_s = (jnp.pad(s_params[b_key].astype(jnp.float32), (0, pad_v)) if pad_v > 0 else s_params[b_key].astype(jnp.float32)) if b_key is not None else None
            hs_blks = h_s.reshape(n_blks, blk_tok, -1)
            tgt_blks = resp_1[0].astype(jnp.int32).reshape(n_blks, blk_tok)

            def _blk(carry, xs):
                hs_b, tgt_b = xs
                valid_v = (jnp.arange(v_pad) < vocab_size)[None, :] if pad_v > 0 else None
                logits_b = jnp.matmul(hs_b.astype(jnp.bfloat16), jnp.swapaxes(w_s, 0, 1), preferred_element_type=jnp.float32)
                if b_s is not None:
                    logits_b = logits_b + b_s[None, :]
                logits_b = logits_b * jnp.float32(inv_temp)
                masked_s = jnp.where(valid_v, logits_b, jnp.float32(-1e30)) if pad_v > 0 else logits_b
                max_s = jax.lax.stop_gradient(jnp.max(masked_s, axis=-1, keepdims=True))
                exp_s = jnp.where(valid_v, jnp.exp(masked_s - max_s), jnp.float32(0.0)) if pad_v > 0 else jnp.exp(masked_s - max_s)
                lse_s = jnp.log(jnp.sum(exp_s, axis=-1, keepdims=True)) + max_s
                top_v, top_ids = jax.lax.top_k(masked_s, top_k)
                return carry, {
                    "sampled_log_probs": jnp.take_along_axis(masked_s, tgt_b[:, None], axis=-1)[:, 0] - lse_s[:, 0],
                    "topk_ids": top_ids.astype(jnp.int32),
                    "topk_log_probs": top_v - lse_s,
                }

            _, scanned = jax.lax.scan(_blk, jnp.int32(0), (hs_blks, tgt_blks))
            return {k: v.reshape(1, resp_len, *v.shape[2:]) for k, v in scanned.items()}

        @jax.jit
        def compiled_fn(s_params, s_bufs, inp_8, msk_8, pos_8, resp_8):
            return jax.vmap(score_student_one, in_axes=(None, None, 0, 0, 0, 0))(
                s_params, s_bufs, inp_8, msk_8, pos_8, resp_8
            )

        return self._lru_store(self._compiled_student_topk_scorers, key, compiled_fn)

    def _get_query_scorer(self, arch_sig: Any, total_seq: int, resp_len: int):
        key = (arch_sig, total_seq, resp_len)
        cached = self._lru_lookup(self._compiled_query_scorers, key)
        if cached is not None:
            return cached

        import jax
        import jax.numpy as jnp
        from torchax.interop import jax_view, torch_view

        env = self._torchax_env
        arch = self._teacher_arch_by_sig[arch_sig]
        m_mod = arch["mod"]
        lm_head_mod = arch["lm_head"]
        w_key, b_key = arch["w_key"], arch["b_key"]
        vocab_size, v_pad = arch["vocab_size"], arch["v_pad"]
        pad_v = v_pad - vocab_size
        inv_temp = 1.0 / float(self.config.rollout.temperature)
        lm_keep = min(total_seq, resp_len + 1)
        blk_tok = 16
        n_blks = resp_len // blk_tok

        def query_one(m_params, m_bufs, inp_1, msk_1, pos_1, resp_1, qids_1):
            with env, _bypass_lm_head(lm_head_mod):
                mp_t = {k: torch_view(v) for k, v in m_params.items()}
                buf_t = {k: torch_view(v) for k, v in m_bufs.items()}
                m_out = torch.func.functional_call(
                    m_mod,
                    (mp_t, buf_t),
                    (),
                    dict(
                        input_ids=torch_view(inp_1).long(),
                        attention_mask=torch_view(msk_1).long(),
                        position_ids=torch_view(pos_1).long(),
                        use_cache=False,
                        logits_to_keep=lm_keep,
                        return_dict=True,
                    ),
                )
                h_m = jax_view(m_out.logits[:, -resp_len - 1 : -1, :])[0]

            w_m = jnp.pad(m_params[w_key].astype(jnp.bfloat16), ((0, pad_v), (0, 0))) if pad_v > 0 else m_params[w_key].astype(jnp.bfloat16)
            b_m = (jnp.pad(m_params[b_key].astype(jnp.float32), (0, pad_v)) if pad_v > 0 else m_params[b_key].astype(jnp.float32)) if b_key is not None else None
            hm_blks = h_m.reshape(n_blks, blk_tok, -1)
            tgt_blks = resp_1[0].astype(jnp.int32).reshape(n_blks, blk_tok)
            qid_blks = qids_1[0].astype(jnp.int32).reshape(n_blks, blk_tok, -1)

            def _blk(carry, xs):
                hm_b, tgt_b, qid_b = xs
                valid_v = (jnp.arange(v_pad) < vocab_size)[None, :] if pad_v > 0 else None
                logits_b = jnp.matmul(hm_b.astype(jnp.bfloat16), jnp.swapaxes(w_m, 0, 1), preferred_element_type=jnp.float32)
                if b_m is not None:
                    logits_b = logits_b + b_m[None, :]
                logits_b = logits_b * jnp.float32(inv_temp)
                masked_m = jnp.where(valid_v, logits_b, jnp.float32(-1e30)) if pad_v > 0 else logits_b
                max_m = jax.lax.stop_gradient(jnp.max(masked_m, axis=-1, keepdims=True))
                exp_m = jnp.where(valid_v, jnp.exp(masked_m - max_m), jnp.float32(0.0)) if pad_v > 0 else jnp.exp(masked_m - max_m)
                lse_m = jnp.log(jnp.sum(exp_m, axis=-1, keepdims=True)) + max_m
                return carry, {
                    "sampled_log_probs": jnp.take_along_axis(masked_m, tgt_b[:, None], axis=-1)[:, 0] - lse_m[:, 0],
                    "queried_log_probs": jnp.take_along_axis(masked_m, qid_b, axis=-1) - lse_m,
                }

            _, scanned = jax.lax.scan(_blk, jnp.int32(0), (hm_blks, tgt_blks, qid_blks))
            return {k: v.reshape(1, resp_len, *v.shape[2:]) for k, v in scanned.items()}

        @jax.jit
        def compiled_fn(m_params, m_bufs, inp_8, msk_8, pos_8, resp_8, qids_8):
            return jax.vmap(query_one, in_axes=(None, None, 0, 0, 0, 0, 0))(
                m_params, m_bufs, inp_8, msk_8, pos_8, resp_8, qids_8
            )

        return self._lru_store(self._compiled_query_scorers, key, compiled_fn)

    def _pool_scores(self, data: DataProto, *, calibration: bool = False) -> DataProto:
        import jax
        from opd.scoring.multi_teacher import centered_displacement, expert_align, mixed_log_target, trust_weights

        dp = self.num_local_cores
        times: dict[str, float] = {
            "time/student_scoring": 0.0,
            "time/teacher_scoring": 0.0,
            "time/reference_scoring": 0.0,
            "time/routing": 0.0,
        }

        s_data, inv_perm = self._sort_dataproto_by_seq_len(data)
        chunk_specs = [self._prepare_dp_chunk(s_data[off : off + dp].batch) for off in range(0, len(s_data), dp)]
        self._prepare_hbm_for_scoring(chunk_specs)
        if self._student_params_jax is None:
            self._student_params_jax = self._replicate_module_params_to_tpu(self.actor_module)

        # 1. Score student once across all DP chunks
        t0 = time.perf_counter()
        old_sampled_chunks: list[torch.Tensor] = []
        old_topk_ids_chunks: list[torch.Tensor] = []
        old_topk_lp_chunks: list[torch.Tensor] = []
        qids_jax_chunks = []
        for arrays, actual_n, total_seq, resp_len, orig_resp_len in chunk_specs:
            def _exec_s_topk(arrays=arrays, total_seq=total_seq, resp_len=resp_len):
                s_fn = self._get_student_topk_scorer(total_seq, resp_len)
                res = s_fn(
                    self._student_params_jax,
                    self._student_buffers_jax,
                    arrays["input_ids"],
                    arrays["attention_mask"],
                    arrays["position_ids"],
                    arrays["responses"],
                )
                jax.block_until_ready(res["sampled_log_probs"])
                return res

            s_out = self._call_with_hbm_oom_retry(_exec_s_topk)
            qids_jax_chunks.append(s_out["topk_ids"])
            old_sampled_chunks.append(torch.from_numpy(np.asarray(s_out["sampled_log_probs"])[:actual_n, 0, :orig_resp_len].copy()))
            old_topk_ids_chunks.append(torch.from_numpy(np.asarray(s_out["topk_ids"])[:actual_n, 0, :orig_resp_len].copy()).long())
            old_topk_lp_chunks.append(torch.from_numpy(np.asarray(s_out["topk_log_probs"])[:actual_n, 0, :orig_resp_len].copy()))
            self._delete_jax_arrays(
                (s_out["sampled_log_probs"], s_out["topk_log_probs"]),
                self._protected_array_ids(s_out["topk_ids"]),
            )
            del s_out
        times["time/student_scoring"] = time.perf_counter() - t0

        old_sampled = torch.cat(old_sampled_chunks, dim=0)
        old_topk_ids = torch.cat(old_topk_ids_chunks, dim=0)
        old_topk_lp = torch.cat(old_topk_lp_chunks, dim=0)

        # 2. Score each teacher in pool sequentially (only 1 teacher in TPU HBM at a time!)
        old_t, old_r = self._active_teacher_jax, self._reference_jax
        self._active_teacher_jax = None
        self._reference_jax = None
        self._delete_jax_arrays((old_t, old_r), self._protected_array_ids())
        del old_t, old_r
        teacher_queried_list: list[torch.Tensor] = []
        teacher_sampled_list: list[torch.Tensor] = []
        for t_idx, path in enumerate(self.pool_paths):
            t_start = time.perf_counter()
            t_arch = self._arch_for_path(path)
            t_params = self._put_cpu_params_to_tpu(self._teacher_cpu_cache[path])
            q_chunks, smp_chunks = [], []
            try:
                for c_idx, (arrays, actual_n, total_seq, resp_len, orig_resp_len) in enumerate(chunk_specs):
                    qids_c = qids_jax_chunks[c_idx]

                    def _exec_q(arrays=arrays, qids_c=qids_c, total_seq=total_seq, resp_len=resp_len):
                        q_fn = self._get_query_scorer(t_arch["sig"], total_seq, resp_len)
                        res = q_fn(
                            t_params,
                            t_arch["buffers"],
                            arrays["input_ids"],
                            arrays["attention_mask"],
                            arrays["position_ids"],
                            arrays["responses"],
                            qids_c,
                        )
                        jax.block_until_ready(res["sampled_log_probs"])
                        return res

                    q_out = self._call_with_hbm_oom_retry(_exec_q)
                    q_chunks.append(torch.from_numpy(np.asarray(q_out["queried_log_probs"])[:actual_n, 0, :orig_resp_len].copy()))
                    smp_chunks.append(torch.from_numpy(np.asarray(q_out["sampled_log_probs"])[:actual_n, 0, :orig_resp_len].copy()))
                    self._delete_jax_arrays(q_out, self._protected_array_ids(t_params, t_arch["buffers"], qids_c))
                    del q_out
            finally:
                self._delete_jax_arrays(t_params, self._protected_array_ids(t_arch["buffers"]))
                del t_params
            el = time.perf_counter() - t_start
            times["time/teacher_scoring"] += el
            times[f"time/teacher_{t_idx}_scoring"] = el
            teacher_queried_list.append(torch.cat(q_chunks, dim=0))
            teacher_sampled_list.append(torch.cat(smp_chunks, dim=0))

        q_all = torch.stack(teacher_queried_list, dim=-2)
        sampled_q_all = torch.stack(teacher_sampled_list, dim=-1)

        # 3. Score frozen reference on student Top-K support
        r_start = time.perf_counter()
        ref_path = str(Path(self.native["reference"]).resolve())
        if ref_path in self.pool_paths:
            ref_queried = teacher_queried_list[self.pool_paths.index(ref_path)]
        else:
            r_arch = self._arch_for_path(ref_path)
            r_params = self._put_cpu_params_to_tpu(self._teacher_cpu_cache[ref_path])
            r_chunks = []
            try:
                for c_idx, (arrays, actual_n, total_seq, resp_len, orig_resp_len) in enumerate(chunk_specs):
                    qids_c = qids_jax_chunks[c_idx]

                    def _exec_rq(arrays=arrays, qids_c=qids_c, total_seq=total_seq, resp_len=resp_len):
                        q_fn = self._get_query_scorer(r_arch["sig"], total_seq, resp_len)
                        res = q_fn(
                            r_params,
                            r_arch["buffers"],
                            arrays["input_ids"],
                            arrays["attention_mask"],
                            arrays["position_ids"],
                            arrays["responses"],
                            qids_c,
                        )
                        jax.block_until_ready(res["queried_log_probs"])
                        return res

                    r_out = self._call_with_hbm_oom_retry(_exec_rq)
                    r_chunks.append(torch.from_numpy(np.asarray(r_out["queried_log_probs"])[:actual_n, 0, :orig_resp_len].copy()))
                    self._delete_jax_arrays(r_out, self._protected_array_ids(r_params, r_arch["buffers"], qids_c))
                    del r_out
            finally:
                self._delete_jax_arrays(r_params, self._protected_array_ids(r_arch["buffers"]))
                del r_params
            ref_queried = torch.cat(r_chunks, dim=0)
        self._delete_jax_arrays(
            ([cs[0] for cs in chunk_specs], qids_jax_chunks),
            self._protected_array_ids(),
        )
        chunk_specs.clear()
        qids_jax_chunks.clear()
        times["time/reference_scoring"] = time.perf_counter() - r_start

        # 4. Compute exact ExpertAlign / TrustMOPD targets & diagnostics
        rt_start = time.perf_counter()
        mask = s_data.batch["response_mask"].bool()
        count = mask.double().sum()
        tensors: dict[str, torch.Tensor] = {}

        if self.method.name == "mopd_router":
            weights = expert_align(
                old_topk_lp,
                q_all,
                ref_queried,
                weighting=self.method.config.get("weighting"),
                margin=self.method.config.get("alignment_epsilon"),
            )
            routed_adv = (weights * (sampled_q_all - old_sampled.unsqueeze(-1))).sum(-1)
            tensors = {
                "old_log_probs": old_sampled,
                "teacher_log_probs": sampled_q_all[..., 0],
                "student_topk_ids": old_topk_ids,
                "routed_advantage": routed_adv,
            }
            routing_sums = (weights.double() * mask.unsqueeze(-1)).sum((0, 1))
        else:
            displacement = centered_displacement(q_all, ref_queried)
            if calibration:
                total = displacement[mask].double().sum(0)
                self._calibration_sum = total if self._calibration_sum is None else self._calibration_sum + total
                self._calibration_count = count if self._calibration_count is None else self._calibration_count + count
                times["time/routing"] = time.perf_counter() - rt_start
                self._maximum_metrics(times)
                return DataProto.from_dict(tensors={"response_mask": data.batch["response_mask"]}, meta_info={"scoring_metrics": times})
            if not self.prepared or self.scales is None:
                raise RuntimeError("TrustMOPD requires frozen offline calibration before updates")
            weights = trust_weights(displacement, self.scales.to(q_all), self.method.config.get("gamma"))
            tensors = {
                "old_log_probs": old_sampled,
                "teacher_log_probs": sampled_q_all[..., 0],
                "student_topk_ids": old_topk_ids,
                "mixed_teacher_topk_log_probs": mixed_log_target(q_all, weights),
            }
            routing_sums = (weights.double() * mask.unsqueeze(-1)).sum((0, 1))

        times["time/routing"] = time.perf_counter() - rt_start
        count_vec = torch.tensor([float(count.item())], dtype=torch.float64)
        self._gloo_allreduce_sum(count_vec)
        self._gloo_allreduce_sum(routing_sums)
        denom = max(count_vec.item(), 1.0)
        for j, total_w in enumerate(routing_sums):
            times[f"routing/teacher_{j}_weight"] = float(total_w.item() / denom)
        times["routing/supervised_fraction"] = float(routing_sums.sum().item() / denom)
        self._maximum_metrics(times)
        tensors = {k: v[inv_perm] for k, v in tensors.items()}
        return DataProto.from_dict(tensors=tensors, meta_info={"scoring_metrics": times})

    def _get_hidden_extractor(self, arch_sig: Any, total_seq: int, resp_len: int, n_layers: int):
        key = (arch_sig, total_seq, resp_len, n_layers)
        cached = self._lru_lookup(self._compiled_hidden_extractors, key)
        if cached is not None:
            return cached

        import jax
        from torchax.interop import jax_view, torch_view
        from opd.scoring.representations import selected_representations

        env = self._torchax_env
        arch = self._teacher_arch_by_sig[arch_sig]
        m_mod = arch["mod"]
        lm_head_mod = arch["lm_head"]
        lm_keep = min(total_seq, 2 * resp_len)

        def extract_one(m_params, m_bufs, inp_1, msk_1, pos_1):
            with env, _bypass_lm_head(lm_head_mod), selected_representations(m_mod, resp_len, n_layers) as captured:
                mp_t = {k: torch_view(v) for k, v in m_params.items()}
                buf_t = {k: torch_view(v) for k, v in m_bufs.items()}
                _ = torch.func.functional_call(
                    m_mod,
                    (mp_t, buf_t),
                    (),
                    dict(
                        input_ids=torch_view(inp_1).long(),
                        attention_mask=torch_view(msk_1).long(),
                        position_ids=torch_view(pos_1).long(),
                        use_cache=False,
                        logits_to_keep=lm_keep,
                        return_dict=True,
                    ),
                )
                return {idx: jax_view(captured[idx]) for idx in range(n_layers)}

        @jax.jit
        def compiled_fn(m_params, m_bufs, inp_8, msk_8, pos_8):
            return jax.vmap(extract_one, in_axes=(None, None, 0, 0, 0))(m_params, m_bufs, inp_8, msk_8, pos_8)

        return self._lru_store(self._compiled_hidden_extractors, key, compiled_fn)

    @register(dispatch_mode=Dispatch.DP_COMPUTE_PROTO)
    def prepare_method_batch(self, data: DataProto) -> DataProto:
        import jax

        if self.prepared:
            raise RuntimeError("Preparation is already complete")
        if self.method.name == "trust_mopd":
            return self._pool_scores(data, calibration=True)
        if self.projector is None:
            raise RuntimeError("No latent projection to initialize")

        dp = self.num_local_cores
        started = time.perf_counter()
        if self._student_params_jax is None:
            self._student_params_jax = self._replicate_module_params_to_tpu(self.actor_module)
        if self._active_teacher_jax is None and self._active_teacher_path is not None:
            self._active_teacher_jax = self._put_cpu_params_to_tpu(self._teacher_cpu_cache[self._active_teacher_path])
        s_arch = self._teacher_arch_by_sig[self._student_arch_sig]
        t_arch = self._arch_for_path(self._active_teacher_path)
        s_data, _ = self._sort_dataproto_by_seq_len(data)

        for off in range(0, len(s_data), dp):
            chunk_td = s_data[off : off + dp].batch
            arrays, actual_n, total_seq, resp_len, orig_resp_len = self._prepare_dp_chunk(chunk_td)

            def _exec_cal_hid(arrays=arrays, total_seq=total_seq, resp_len=resp_len):
                t_ext = self._get_hidden_extractor(t_arch["sig"], total_seq, resp_len, 1)
                s_ext = self._get_hidden_extractor(s_arch["sig"], total_seq, resp_len, 1)
                th = t_ext(self._active_teacher_jax, t_arch["buffers"], arrays["input_ids"], arrays["attention_mask"], arrays["position_ids"])[0]
                sh = s_ext(self._student_params_jax, self._student_buffers_jax, arrays["input_ids"], arrays["attention_mask"], arrays["position_ids"])[0]
                jax.block_until_ready(sh)
                return th, sh

            t_hid, s_hid = self._call_with_hbm_oom_retry(_exec_cal_hid)
            t_np = np.asarray(t_hid.astype("float32"))[:actual_n, 0, :orig_resp_len]
            s_np = np.asarray(s_hid.astype("float32"))[:actual_n, 0, :orig_resp_len]
            self._delete_jax_arrays((t_hid, s_hid, arrays), self._protected_array_ids(self._active_teacher_jax, t_arch["buffers"]))
            del t_hid, s_hid, arrays
            for i in range(actual_n):
                mask_i = chunk_td["response_mask"][i, :orig_resp_len].bool()
                s_i = torch.from_numpy(s_np[i])[mask_i]
                t_i = torch.from_numpy(t_np[i])[mask_i]
                if len(s_i) == 0:
                    continue
                n = min(512, len(s_i))
                indices = torch.linspace(0, max(0, len(s_i) - 1), n).long()
                s_sub, t_sub = s_i[indices].double(), t_i[indices].double()
                xx, xy = s_sub.T @ s_sub, s_sub.T @ t_sub
                self._ridge_xx = xx if self._ridge_xx is None else self._ridge_xx + xx
                self._ridge_xy = xy if self._ridge_xy is None else self._ridge_xy + xy

        old_t = self._active_teacher_jax
        self._active_teacher_jax = None
        self._delete_jax_arrays(old_t, self._protected_array_ids())
        del old_t

        metrics = {"time/projector_calibration": time.perf_counter() - started}
        self._maximum_metrics(metrics)
        return DataProto.from_dict(tensors={"response_mask": data.batch["response_mask"]}, meta_info={"scoring_metrics": metrics})

    @register(dispatch_mode=Dispatch.ONE_TO_ALL)
    def finish_preparation(self):
        if self.prepared:
            raise RuntimeError("Preparation cannot be repeated")
        if self.method.name == "trust_mopd":
            if self._calibration_sum is None or self._calibration_count is None:
                raise ValueError("No calibration batches were collected")
            c_vec = torch.tensor([float(self._calibration_count.item())], dtype=torch.float64)
            self._gloo_allreduce_sum(self._calibration_sum)
            self._gloo_allreduce_sum(c_vec)
            self.scales = (self._calibration_sum / max(c_vec.item(), 1.0)).float()
            if not torch.isfinite(self.scales).all() or (self.scales <= 0).any():
                raise ValueError("Calibration has zero/nonfinite displacement; check reference, teachers and K")
            self._calibration_sum = self._calibration_count = None
        else:
            if self._ridge_xx is None or self._ridge_xy is None or self.projector is None:
                raise ValueError("No ridge calibration states collected")
            self._gloo_allreduce_sum(self._ridge_xx)
            self._gloo_allreduce_sum(self._ridge_xy)
            if not self._ridge_xx.diag().sum() > 0:
                raise ValueError("Ridge calibration contains no nonzero valid representations")
            d = self._ridge_xx.shape[0]
            xx_reg = self._ridge_xx.clone()
            xx_reg.diagonal().add_(float(self.method.config.get("ridge_coefficient")) * d)
            weight = torch.linalg.solve(xx_reg, self._ridge_xy).T.float()
            if not torch.isfinite(weight).all():
                raise FloatingPointError("Non-finite ridge projector")
            with torch.no_grad():
                self.projector.weight.copy_(weight)
            self._ridge_xx = self._ridge_xy = None
        self.prepared = True
        self._gloo_barrier()
        return {"prepared": True, "scales": self.scales.cpu().tolist() if self.scales is not None else None}

    @register(dispatch_mode=Dispatch.DP_COMPUTE_PROTO)
    def score_batch(self, data: DataProto) -> DataProto:
        from opd.scoring.multi_teacher import latent_rewards

        if not self.prepared:
            raise RuntimeError("Native MOPD preparation has not completed")
        if self.method.name in POOL_METHODS:
            return self._pool_scores(data)

        scores = super().score_batch(data)
        mask = data.batch["response_mask"]
        rewards = latent_rewards(scores.batch["old_student_topk_log_probs"], scores.batch["teacher_on_student_topk"], mask)
        sigma = self._tpu_reward_scale(rewards, mask)
        alpha = min(1.0, self.teacher_updates[self._active_teacher_path] / self.latent["crossfade_updates"])
        scores.batch["fixed_topk_advantages"] = rewards / sigma
        scores.batch["latent_token_weight"] = torch.full_like(scores.batch["old_log_probs"], alpha)
        scores.meta_info["scoring_metrics"].update({
            "latent/reward_std": float(sigma.item()),
            "latent/token_weight": float(alpha),
            "latent/representation_weight": float(1.0 - alpha),
            "latent/teacher_updates": int(self.teacher_updates[self._active_teacher_path]),
        })
        return scores

    def _get_latent_grad_fn(self, t_sig: Any, total_seq: int, resp_len: int, n_layers: int, has_proj: bool):
        key = (t_sig, total_seq, resp_len, n_layers, has_proj)
        cached = self._lru_lookup(self._compiled_latent_grad_fns, key)
        if cached is not None:
            return cached

        import jax
        import jax.numpy as jnp
        from torchax.interop import jax_view, torch_view
        from opd.scoring.representations import selected_representations

        env = self._torchax_env
        s_arch = self._teacher_arch_by_sig[self._student_arch_sig]
        t_arch = self._teacher_arch_by_sig[t_sig]
        s_mod, s_lm_head = s_arch["mod"], s_arch["lm_head"]
        t_mod, t_lm_head = t_arch["mod"], t_arch["lm_head"]
        w_key, b_key = s_arch["w_key"], s_arch["b_key"]
        vocab_size, v_pad = s_arch["vocab_size"], s_arch["v_pad"]
        pad_v = v_pad - vocab_size
        inv_temp = 1.0 / float(self.config.rollout.temperature)
        method = self.method
        lm_keep = min(total_seq, resp_len + 1)
        blk_tok = 16
        n_blks = resp_len // blk_tok

        def _safe_l2_normalize(x_f32, mask_bool):
            xm = jnp.where(mask_bool[:, None], x_f32, jnp.float32(0.0))
            sq = jnp.sum(jnp.square(xm), axis=-1, keepdims=True)
            safe_sq = jnp.where(sq > jnp.float32(1e-24), sq, jnp.float32(1e-24))
            return jnp.where(sq > jnp.float32(1e-24), xm / jnp.sqrt(safe_sq), jnp.float32(0.0))

        def latent_seq_loss(s_params, proj_w, s_bufs, inp_1, msk_1, pos_1, resp_1, rmask_1, rep_mask_1, t_states_1, extra_1, rep_scale):
            t_states = [jax.lax.stop_gradient(t_states_1[idx][0]) for idx in range(n_layers)]

            with env, _bypass_lm_head(s_lm_head), selected_representations(s_mod, resp_len, n_layers) as s_cap:
                sp_t = {k: torch_view(v) for k, v in s_params.items()}
                sbuf_t = {k: torch_view(v) for k, v in s_bufs.items()}
                s_out = torch.func.functional_call(
                    s_mod,
                    (sp_t, sbuf_t),
                    (),
                    dict(
                        input_ids=torch_view(inp_1).long(),
                        attention_mask=torch_view(msk_1).long(),
                        position_ids=torch_view(pos_1).long(),
                        use_cache=False,
                        logits_to_keep=lm_keep,
                        return_dict=True,
                    ),
                )
                h_s = jax_view(s_out.logits[:, -resp_len - 1 : -1, :])[0]
                s_states = [jax_view(s_cap[idx])[0] for idx in range(n_layers)]

            rep_bool = rep_mask_1[0] != 0
            pen_acc = jnp.zeros((resp_len,), dtype=jnp.float32)
            for idx in range(n_layers):
                sj = s_states[idx].astype(jnp.float32)
                if has_proj:
                    sj = jnp.matmul(sj, jnp.swapaxes(proj_w, 0, 1), preferred_element_type=jnp.float32)
                tj = t_states[idx].astype(jnp.float32)
                su = _safe_l2_normalize(sj, rep_bool)
                tu = _safe_l2_normalize(tj, rep_bool)
                pen_acc = pen_acc + jnp.where(rep_bool, jnp.mean(jnp.square(su - tu), axis=-1), jnp.float32(0.0))
            rep_loss_1 = (pen_acc / jnp.float32(n_layers)) * rep_scale

            w_s = jnp.pad(s_params[w_key].astype(jnp.bfloat16), ((0, pad_v), (0, 0))) if pad_v > 0 else s_params[w_key].astype(jnp.bfloat16)
            b_s = (jnp.pad(s_params[b_key].astype(jnp.float32), (0, pad_v)) if pad_v > 0 else s_params[b_key].astype(jnp.float32)) if b_key is not None else None
            hs_blks = h_s.reshape(n_blks, blk_tok, -1)
            tgt_blks = resp_1[0].astype(jnp.int32).reshape(n_blks, blk_tok)
            sid_blks = extra_1["student_topk_ids"][0].astype(jnp.int32).reshape(n_blks, blk_tok, -1)

            @jax.checkpoint
            def _feat_blk(carry, xs):
                hs_b, tgt_b, sid_b = xs
                valid_v = (jnp.arange(v_pad) < vocab_size)[None, :] if pad_v > 0 else None
                logits_b = jnp.matmul(hs_b.astype(jnp.bfloat16), jnp.swapaxes(w_s, 0, 1), preferred_element_type=jnp.float32)
                if b_s is not None:
                    logits_b = logits_b + b_s[None, :]
                logits_b = logits_b * jnp.float32(inv_temp)
                masked_s = jnp.where(valid_v, logits_b, jnp.float32(-1e30)) if pad_v > 0 else logits_b
                max_s = jax.lax.stop_gradient(jnp.max(masked_s, axis=-1, keepdims=True))
                exp_s = jnp.where(valid_v, jnp.exp(masked_s - max_s), jnp.float32(0.0)) if pad_v > 0 else jnp.exp(masked_s - max_s)
                lse_s = jnp.log(jnp.sum(exp_s, axis=-1, keepdims=True)) + max_s
                return carry, {
                    "student_log_probs": jnp.take_along_axis(masked_s, tgt_b[:, None], axis=-1)[:, 0] - lse_s[:, 0],
                    "student_on_student_topk": jnp.take_along_axis(masked_s, sid_b, axis=-1) - lse_s,
                }

            _, feat_scanned = jax.lax.scan(_feat_blk, jnp.int32(0), (hs_blks, tgt_blks, sid_blks))

            with env:
                rmask_t = torch_view(rmask_1).float()
                ex_t = {
                    k: (torch_view(v).long() if k.endswith("_ids") else torch_view(v).float())
                    for k, v in extra_1.items()
                }
                current = {
                    k: torch_view(v.reshape(1, resp_len, *v.shape[2:])).float()
                    for k, v in feat_scanned.items()
                }
                vals = dict(ex_t)
                vals.update(
                    current,
                    mask=rmask_t.bool(),
                    latent_rep_loss=torch_view(rep_loss_1[None, :]).float(),
                )
                tok_loss = method.loss(DistillationBatch(**vals)).token_loss * rmask_t
                total = tok_loss.sum()
                return jax_view(total), jax_view(total)

        import functools
        grad_argnums = (0, 1) if has_proj else 0
        grad_one = jax.value_and_grad(latent_seq_loss, argnums=grad_argnums, has_aux=True)
        s_out_shardings = {name: self._param_sharding(shape) for name, shape in self._student_arch_sig}

        @functools.partial(jax.jit, out_shardings=(self.rep_sharding, s_out_shardings, self.rep_sharding))
        def compiled_grad(s_params, proj_w, s_bufs, inp_8, msk_8, pos_8, resp_8, rmask_8, rep_mask_8, t_states_8, extra_8, rep_scale):
            (losses, _), grads = jax.vmap(
                grad_one, in_axes=(None, None, None, 0, 0, 0, 0, 0, 0, 0, 0, None)
            )(s_params, proj_w, s_bufs, inp_8, msk_8, pos_8, resp_8, rmask_8, rep_mask_8, t_states_8, extra_8, rep_scale)
            if has_proj:
                s_grads, p_grads = grads
                return (
                    jnp.sum(losses),
                    jax.tree_util.tree_map(lambda g: jnp.sum(g, axis=0), s_grads),
                    jnp.sum(p_grads, axis=0),
                )
            return (
                jnp.sum(losses),
                jax.tree_util.tree_map(lambda g: jnp.sum(g, axis=0), grads),
                jnp.zeros((1,), dtype=jnp.float32),
            )

        return self._lru_store(self._compiled_latent_grad_fns, key, compiled_grad)

    @register(dispatch_mode=Dispatch.DP_COMPUTE_PROTO)
    def update_opd(self, data: DataProto) -> DataProto:
        if not self.prepared:
            raise RuntimeError("Preparation must finish before optimizer updates")
        if self.method.name != "latent_mopd":
            out = super().update_opd(data)
            self.teacher_updates[self._active_teacher_path] += 1
            return out

        from opd.scoring.representations import representation_mask

        alpha = float(data.batch["latent_token_weight"][0, 0].item())
        if alpha >= 1.0:
            data.batch["latent_rep_loss"] = torch.zeros_like(data.batch["old_log_probs"])
            out = super().update_opd(data)
            self.teacher_updates[self._active_teacher_path] += 1
            return out

        import jax
        import jax.numpy as jnp

        if self._active_teacher_jax is None and self._active_teacher_path is not None:
            self._active_teacher_jax = self._put_cpu_params_to_tpu(self._teacher_cpu_cache[self._active_teacher_path])

        data, _ = self._sort_dataproto_by_seq_len(data)
        mask = data.batch["response_mask"]
        rep_mask_all = representation_mask(mask, self.latent["last_tokens"])
        counts = torch.stack([mask.double().sum(), rep_mask_all.double().sum()])
        self._gloo_allreduce_sum(counts)
        global_tokens = counts[0].item()
        if global_tokens <= 0:
            raise ValueError("Cannot update from a batch without generated tokens")
        rep_scale_val = float((counts[0] / counts[1].clamp_min(1)).item()) * float(self.latent["rep_coefficient"])

        valid_fields = {field.name for field in fields(DistillationBatch)} - {
            "mask", "student_log_probs", "student_on_teacher_topk", "student_on_student_topk",
            "student_full_log_probs", "teacher_full_log_probs", "latent_rep_loss",
        }
        extra_keys = tuple(sorted(k for k in valid_fields if k in data.batch.keys()))
        dp = self.num_local_cores
        n_layers = int(self.latent["layers"])
        t_arch = self._arch_for_path(self._active_teacher_path)

        # Precompute stop-gradient teacher hidden states across chunks, then release
        # teacher weights from TPU HBM before student backward pass.
        precomputed_t_states: dict[int, tuple[np.ndarray, ...]] = {}
        for offset in range(0, len(data), dp):
            chunk_td = data[offset : offset + dp].batch
            arrays, _, total_seq, resp_len, _ = self._prepare_dp_chunk(chunk_td)

            def _exec_thid(arrays=arrays, total_seq=total_seq, resp_len=resp_len):
                t_ext = self._get_hidden_extractor(t_arch["sig"], total_seq, resp_len, n_layers)
                res = t_ext(
                    self._active_teacher_jax,
                    t_arch["buffers"],
                    arrays["input_ids"],
                    arrays["attention_mask"],
                    arrays["position_ids"],
                )
                jax.block_until_ready(res[0])
                return res

            t_out_dict = self._call_with_hbm_oom_retry(_exec_thid)
            precomputed_t_states[offset] = tuple(
                np.asarray(t_out_dict[idx].astype(jnp.bfloat16).view(jnp.uint16)).copy()
                for idx in range(n_layers)
            )
            self._delete_jax_arrays((t_out_dict, arrays), self._protected_array_ids(self._active_teacher_jax, t_arch["buffers"]))
            del t_out_dict, arrays

        old_t, old_r = self._active_teacher_jax, self._reference_jax
        self._active_teacher_jax = None
        self._reference_jax = None
        self._delete_jax_arrays((old_t, old_r), self._protected_array_ids())
        del old_t, old_r

        has_proj = self.projector is not None
        proj_w_jax = (
            jax.device_put(jnp.asarray(self.projector.weight.detach().float().contiguous().numpy()), self.rep_sharding)
            if has_proj
            else jax.device_put(jnp.zeros((1, 1), dtype=jnp.float32), self.rep_sharding)
        )
        rep_scale_jax = jax.device_put(jnp.float32(rep_scale_val), self.rep_sharding)

        started = time.perf_counter()
        init_f32, add_f32 = self._get_grad_accum_fns()
        accum_grads_jax: dict[str, Any] | None = None
        accum_proj_grad_jax: Any = None
        local_loss_sum = 0.0

        for offset in range(0, len(data), dp):
            chunk_td = data[offset : offset + dp].batch
            arrays, actual_n, total_seq, resp_len, orig_resp_len = self._prepare_dp_chunk(chunk_td)
            pad_right = resp_len - orig_resp_len
            pad_rows = dp - actual_n

            rep_m_chunk = rep_mask_all[offset : offset + dp, :orig_resp_len].to(torch.int32)
            if pad_right > 0:
                rep_m_chunk = torch.cat([rep_m_chunk, torch.zeros((actual_n, pad_right), dtype=torch.int32)], dim=1)
            if pad_rows > 0:
                rep_m_chunk = torch.cat([rep_m_chunk, torch.zeros((pad_rows, resp_len), dtype=torch.int32)], dim=0)
            rep_mask_8 = jax.device_put(jnp.asarray(rep_m_chunk.unsqueeze(1).contiguous().numpy()), self.dp_sharding)

            extra_8 = {}
            for k in extra_keys:
                t = chunk_td[k]
                if pad_right > 0:
                    t = torch.cat([t, torch.zeros((t.shape[0], pad_right, *t.shape[2:]), dtype=t.dtype, device=t.device)], dim=1)
                if pad_rows > 0:
                    t = torch.cat([t, torch.zeros_like(t[:1]).expand(pad_rows, *t.shape[1:])], dim=0)
                t_np = (t.to(torch.int32) if k.endswith("_ids") else t.to(torch.float32)).unsqueeze(1).contiguous().numpy()
                extra_8[k] = jax.device_put(jnp.asarray(t_np), self.dp_sharding)

            t_states_8 = tuple(
                jax.device_put(jnp.asarray(arr).view(jnp.bfloat16), self.dp_sharding)
                for arr in precomputed_t_states.pop(offset)
            )

            if self._student_params_jax is None:
                self._student_params_jax = self._replicate_module_params_to_tpu(self.actor_module)

            def _exec_lgrad(
                arrays=arrays,
                rep_mask_8=rep_mask_8,
                t_states_8=t_states_8,
                extra_8=extra_8,
                total_seq=total_seq,
                resp_len=resp_len,
            ):
                grad_fn = self._get_latent_grad_fn(t_arch["sig"], total_seq, resp_len, n_layers, has_proj)
                loss_j, grads_j, pgrad_j = grad_fn(
                    self._student_params_jax,
                    proj_w_jax,
                    self._student_buffers_jax,
                    arrays["input_ids"],
                    arrays["attention_mask"],
                    arrays["position_ids"],
                    arrays["responses"],
                    arrays["response_mask"],
                    rep_mask_8,
                    t_states_8,
                    extra_8,
                    rep_scale_jax,
                )
                jax.block_until_ready(loss_j)
                return loss_j, grads_j, pgrad_j

            c_loss, c_grads, c_pgrad = self._call_with_hbm_oom_retry(_exec_lgrad)
            c_loss_val = float(c_loss)
            if not np.isfinite(c_loss_val):
                raise FloatingPointError("Non-finite Latent-MOPD loss on TPU")
            local_loss_sum += c_loss_val

            if accum_grads_jax is None:
                accum_grads_jax = init_f32(c_grads)
                if has_proj:
                    accum_proj_grad_jax = c_pgrad.astype(jnp.float32)
            else:
                accum_grads_jax = add_f32(accum_grads_jax, c_grads)
                if has_proj and accum_proj_grad_jax is not None:
                    prev_pg = accum_proj_grad_jax
                    accum_proj_grad_jax = accum_proj_grad_jax + c_pgrad.astype(jnp.float32)
                    self._delete_jax_arrays(prev_pg, self._protected_array_ids(accum_proj_grad_jax))
                    del prev_pg
            jax.block_until_ready(next(iter(accum_grads_jax.values())))
            self._delete_jax_arrays(
                (c_loss, c_pgrad, arrays, rep_mask_8, t_states_8, extra_8),
                self._protected_array_ids(accum_grads_jax, accum_proj_grad_jax, proj_w_jax, rep_scale_jax),
            )
            del c_loss, c_grads, c_pgrad, arrays, rep_mask_8, t_states_8, extra_8

        assert accum_grads_jax is not None
        accum_grads = self._finalize_accum_grads_to_f32_np(accum_grads_jax)
        del accum_grads_jax
        accum_proj_grad: np.ndarray | None = None
        if has_proj and accum_proj_grad_jax is not None:
            accum_proj_grad = np.array(jax.device_get(accum_proj_grad_jax), dtype=np.float32, copy=True)
        self._delete_jax_arrays((proj_w_jax, rep_scale_jax, accum_proj_grad_jax), self._protected_array_ids())
        del proj_w_jax, rep_scale_jax, accum_proj_grad_jax

        self.actor_optimizer.zero_grad(set_to_none=True)
        if self.projector_optimizer is not None:
            self.projector_optimizer.zero_grad(set_to_none=True)

        param_list = []
        flat_views = []
        for name, param in self.actor_module.named_parameters():
            param.grad = torch.from_numpy(accum_grads[name])
            param_list.append(param)
            flat_views.append(param.grad.view(-1))
        if has_proj and self.projector is not None and accum_proj_grad is not None:
            self.projector.weight.grad = torch.from_numpy(accum_proj_grad)
            param_list.append(self.projector.weight)
            flat_views.append(self.projector.weight.grad.view(-1))

        if self._pg is not None and self.world_size > 1:
            flat_buf = torch.cat(flat_views)
            self._gloo_allreduce_sum(flat_buf)
            cursor = 0
            for param in param_list:
                n = param.numel()
                param.grad.copy_(flat_buf[cursor : cursor + n].view_as(param) / global_tokens)
                cursor += n
            del flat_buf
        else:
            for param in param_list:
                param.grad.div_(global_tokens)

        grad_norm = torch.nn.utils.clip_grad_norm_(param_list, float(self.config.actor.grad_clip))
        if not torch.isfinite(grad_norm):
            self.actor_optimizer.zero_grad(set_to_none=True)
            if self.projector_optimizer is not None:
                self.projector_optimizer.zero_grad(set_to_none=True)
            raise FloatingPointError("Non-finite joint Latent-MOPD gradient on TPU")

        if self.projector_optimizer is not None:
            self.projector_optimizer.param_groups[0]["lr"] = self.actor_optimizer.param_groups[0]["lr"]
        self.actor_optimizer.step()
        if self.projector_optimizer is not None:
            self.projector_optimizer.step()
        self.actor_lr_scheduler.step()

        optimizer_steps = [
            int(s["step"].item()) if isinstance(s["step"], torch.Tensor) else int(s["step"])
            for s in self.actor_optimizer.state.values()
            if "step" in s
        ]
        self.actor_optimizer.zero_grad(set_to_none=True)
        if self.projector_optimizer is not None:
            self.projector_optimizer.zero_grad(set_to_none=True)

        sync_seconds = self._sync_student_to_tpu_and_vllm()
        self.teacher_updates[self._active_teacher_path] += 1

        loss_tensor = torch.tensor([local_loss_sum], dtype=torch.float64)
        self._gloo_allreduce_sum(loss_tensor)
        cost_metrics = {
            "time/update": time.perf_counter() - started,
            "time/teacher_in_update": 0.0,
            "time/weight_sync": sync_seconds,
            "peak_gpu_memory_gb": 0.0,
        }
        self._maximum_metrics(cost_metrics)
        metrics = {
            "loss": float(loss_tensor.item() / global_tokens),
            "grad_norm": float(grad_norm.item()),
            "valid_tokens": float(global_tokens),
            "optimizer_updates": 1,
            "optimizer_step": max(optimizer_steps) if optimizer_steps else 0,
            "lr": float(self.actor_lr_scheduler.get_last_lr()[0]),
            **cost_metrics,
        }
        return DataProto(meta_info={"metrics": metrics})

    def _state_identity(self):
        return {
            "native": self.native,
            "method": self.method.name,
            "options": self.method.config.as_dict(),
            "top_k": self.opd_config["top_k"],
        }

    @register(dispatch_mode=Dispatch.ONE_TO_ALL)
    def save_method_state(self, destination: str):
        if not self.prepared:
            raise RuntimeError("Cannot checkpoint incomplete native-MOPD preparation")
        if self.rank == 0:
            state = {
                "identity": self._state_identity(),
                "teacher_updates": self.teacher_updates,
                "scales": self.scales.cpu() if self.scales is not None else None,
                "projector": self.projector.state_dict() if self.projector is not None else None,
                "projector_optimizer": self.projector_optimizer.state_dict() if self.projector_optimizer is not None else None,
            }
            _save_large_file_zero_fuse(lambda p: torch.save(state, p), Path(destination))
        self._gloo_barrier()

    @register(dispatch_mode=Dispatch.ONE_TO_ALL)
    def load_method_state(self, source: str, expected_updates: dict[str, int]):
        state = _torch_load_zero_fuse(Path(source))
        if state.get("identity") != self._state_identity():
            raise ValueError("Native MOPD checkpoint identity changed (pool/reference/K/options)")
        if state.get("teacher_updates") != expected_updates:
            raise ValueError("Native MOPD teacher clocks differ from saved global step")
        self.teacher_updates = dict(expected_updates)
        if self.method.name == "trust_mopd":
            scales = state.get("scales")
            if (
                not isinstance(scales, torch.Tensor)
                or scales.shape != (len(self.pool_paths),)
                or not torch.isfinite(scales).all()
                or (scales <= 0).any()
            ):
                raise ValueError("Missing/invalid TrustMOPD calibration scales")
            self.scales = scales.float().cpu()
        if self.projector is not None:
            self.projector.load_state_dict(state["projector"])
            self.projector_optimizer.load_state_dict(state["projector_optimizer"])
        self.prepared = True
        self._gloo_barrier()


def tpu_worker_class(method: str):
    if method in NATIVE_METHODS:
        return TPUNativeMOPDWorker
    return TPUOPDWorker
