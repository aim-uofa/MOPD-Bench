"""Resolve HF exports and verify teacher/student token and tensor compatibility."""

from collections import Counter
from contextlib import closing
import json
import os
from pathlib import Path
import struct


def resolve_model(value, *, require=False):
    """Resolve an explicit absolute checkpoint path; never map model aliases."""
    if value is None or not str(value).strip():
        raise ValueError("An explicit absolute model path is required")
    path = Path(value).expanduser()
    if not path.is_absolute():
        raise ValueError(f"Model must be an absolute filesystem path, got {str(value)!r}; model aliases are not supported")
    path = path.resolve()
    # A saved training step can be evaluated directly through its HF export.
    if not (path / "config.json").is_file():
        for relative in ("actor/huggingface", "huggingface", "merged_hf"):
            candidate = path / relative
            if (candidate / "config.json").is_file():
                path = candidate
                break
    if require and not (path / "config.json").is_file():
        raise FileNotFoundError(f"No Hugging Face checkpoint/config.json found at {path}")
    return path


def _gcs_blob_location(
    path: Path,
    mounts_path: Path = Path("/proc/mounts"),
    mountinfo_path: Path | None = None,
):
    """Map a Linux GCS FUSE path to (bucket, object_name) without hardcoded mount names."""
    path = Path(os.path.abspath(str(path)))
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
                if path.is_relative_to(mp) and (best is None or mp.is_relative_to(best[0])):
                    best = (mp, source, fstype, fs_root)
        if best and best[2] in {"fuse", "fuse.gcsfuse"}:
            sub = Path(best[3].lstrip("/"))
            rel = path.relative_to(best[0])
            return best[1], (sub / rel).as_posix() if str(sub) not in ("", ".") else rel.as_posix()
    if not mounts_path.is_file():
        return None
    mount = None
    for line in mounts_path.read_text().splitlines():
        parts = line.split()
        if len(parts) >= 3:
            source, mountpoint, fstype = parts[0], Path(parts[1]), parts[2]
            if path.is_relative_to(mountpoint) and (mount is None or mountpoint.is_relative_to(mount[0])):
                mount = (mountpoint, source, fstype)
    if mount and mount[2] in {"fuse", "fuse.gcsfuse"}:
        root_override = os.environ.get("OPD_GCSFUSE_ROOT", "").strip()
        bucket_root = (
            Path(os.path.abspath(root_override))
            if root_override and path.is_relative_to(Path(os.path.abspath(root_override)))
            else mount[0]
        )
        return mount[1], path.relative_to(bucket_root).as_posix()
    return None


def _read_safetensors_header_gcs(shard: Path) -> dict | None:
    """Fetch only the ~20-64 KB safetensors JSON header from GCS without caching multi-GB weights."""
    loc = _gcs_blob_location(shard)
    if loc is None:
        return None
    bucket_name, object_name = loc
    try:
        from google.cloud import storage

        with closing(storage.Client()) as client:
            blob = client.bucket(bucket_name).blob(object_name)
            head8 = blob.download_as_bytes(start=0, end=7, raw_download=True, timeout=60)
            if len(head8) != 8:
                return None
            header_len = struct.unpack("<Q", head8)[0]
            if header_len <= 0 or header_len > 100 * 1024 * 1024:
                return None
            raw_json = blob.download_as_bytes(start=8, end=8 + header_len - 1, raw_download=True, timeout=60)
            if len(raw_json) != header_len:
                return None
            return json.loads(raw_json.decode("utf-8"))
    except Exception:
        return None


def checkpoint_manifest(path):
    """Read safetensors headers only; no GPU allocation or weight conversion."""
    from safetensors import safe_open

    path = resolve_model(path, require=True)
    config = json.loads((path / "config.json").read_text())
    index = path / "model.safetensors.index.json"
    if index.exists():
        weight_map = json.loads(index.read_text())["weight_map"]
        shards = sorted(set(weight_map.values()))
    else:
        weight_map = None
        shards = ["model.safetensors"]
    tensors = {}
    for name in shards:
        shard = path / name
        if shard.resolve().parent != path.resolve():
            raise ValueError(f"Weight index references a file outside the checkpoint: {name}")
        header = _read_safetensors_header_gcs(shard)
        if header is not None:
            for key, meta in header.items():
                if key == "__metadata__":
                    continue
                if key in tensors:
                    raise ValueError(f"Duplicate tensor {key} in {path}")
                tensors[key] = {"shape": list(meta["shape"]), "dtype": meta["dtype"]}
                if weight_map is not None and weight_map.get(key) != name:
                    raise ValueError(f"Weight index mismatch for {key} in {path}")
        else:
            with safe_open(shard, framework="pt", device="cpu") as handle:
                for key in handle.keys():
                    if key in tensors:
                        raise ValueError(f"Duplicate tensor {key} in {path}")
                    view = handle.get_slice(key)
                    tensors[key] = {"shape": view.get_shape(), "dtype": view.get_dtype()}
                    if weight_map is not None and weight_map.get(key) != name:
                        raise ValueError(f"Weight index mismatch for {key} in {path}")
    if weight_map is not None and set(tensors) != set(weight_map):
        raise ValueError(f"Missing indexed tensors in {path}")
    return {"path": str(path), "model_type": config.get("model_type"),
            "architectures": config.get("architectures"), "tensors": tensors,
            "dtype_counts": dict(Counter(t["dtype"] for t in tensors.values()))}


def audit_models(student, teachers):
    from transformers import AutoTokenizer
    from opd.scoring.distributions import validate_tokenizers

    student = resolve_model(student, require=True)
    base = checkpoint_manifest(student)
    tokenizer = AutoTokenizer.from_pretrained(student, local_files_only=True)
    results = {}
    for domain, teacher in teachers.items():
        teacher = resolve_model(teacher, require=True)
        candidate = checkpoint_manifest(teacher)
        vocab_hash = validate_tokenizers(tokenizer, AutoTokenizer.from_pretrained(teacher, local_files_only=True))
        shared = base["tensors"].keys() & candidate["tensors"].keys()
        same_shapes = base["tensors"].keys() == candidate["tensors"].keys() and all(
            base["tensors"][key]["shape"] == candidate["tensors"][key]["shape"] for key in shared)
        # Teacher parameter counts may differ in future runs; equal token
        # semantics are essential for OPD, equal parameter shapes are not.
        results[domain] = {"path": str(teacher), "model_type": candidate["model_type"],
                           "architectures": candidate["architectures"], "tensor_count": len(candidate["tensors"]),
                           "same_tensor_shapes_as_student": same_shapes, "vocabulary_sha256": vocab_hash,
                           "dtype_counts": candidate["dtype_counts"], "format": "huggingface_safetensors",
                           "conversion_required": False}
    return {"student": {k: v for k, v in base.items() if k != "tensors"}, "teachers": results}
