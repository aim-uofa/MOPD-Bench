"""Relative, content-addressed inventories carried with data/ and models/."""
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
import hashlib
import json
import os
from pathlib import Path
import re
import threading

_GCS_BUCKET_RE = re.compile(r"[a-z0-9][a-z0-9._-]{1,220}[a-z0-9]")
_GCS_CLIENT_LOCK = threading.Lock()
_GCS_CLIENT_STATE = {"tried": False, "client": None}


def _io_workers():
    raw = os.environ.get("OPD_ASSET_IO_WORKERS", "").strip()
    if raw.isdigit() and int(raw) > 0:
        return int(raw)
    return 32


def gcsfuse_blob_location(
    target_path,
    *,
    min_bytes=256 * 1024**2,
    mounts_path=Path("/proc/mounts"),
    mountinfo_path=None,
):
    """Detect (bucket_name, object_key, size) when a large file resides on a Linux GCS FUSE mount."""
    p = Path(os.path.abspath(str(target_path)))
    try:
        size = p.stat().st_size
    except OSError:
        return None
    if size < min_bytes:
        return None
    root_override = os.environ.get("OPD_GCSFUSE_ROOT", "").strip()
    mi = (
        mountinfo_path
        if mountinfo_path is not None
        else (Path("/proc/self/mountinfo") if mounts_path == Path("/proc/mounts") else None)
    )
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
                if p.is_relative_to(mp) and (best is None or mp.is_relative_to(best[0])):
                    best = (mp, source, fstype, fs_root)
        if best and best[2] in {"fuse", "fuse.gcsfuse"} and _GCS_BUCKET_RE.fullmatch(best[1]):
            sub = Path(best[3].lstrip("/"))
            rel = p.relative_to(best[0])
            key = (sub / rel).as_posix() if str(sub) not in ("", ".") else rel.as_posix()
            return best[1], key, size
    if not mounts_path.is_file():
        return None
    mount = None
    for line in mounts_path.read_text().splitlines():
        parts = line.split()
        if len(parts) >= 3:
            source, mountpoint, fstype = parts[0], Path(parts[1]), parts[2]
            if p.is_relative_to(mountpoint) and (mount is None or mountpoint.is_relative_to(mount[0])):
                mount = (mountpoint, source, fstype)
    if not (mount and mount[2] in {"fuse", "fuse.gcsfuse"} and _GCS_BUCKET_RE.fullmatch(mount[1])):
        return None
    bucket_root = (
        Path(os.path.abspath(root_override))
        if root_override and p.is_relative_to(Path(os.path.abspath(root_override)))
        else mount[0]
    )
    return mount[1], p.relative_to(bucket_root).as_posix(), size


def _shared_gcs_client():
    if _GCS_CLIENT_STATE["tried"]:
        return _GCS_CLIENT_STATE["client"]
    with _GCS_CLIENT_LOCK:
        if _GCS_CLIENT_STATE["tried"]:
            return _GCS_CLIENT_STATE["client"]
        client = None
        try:
            from google.cloud import storage
            from requests.adapters import HTTPAdapter

            try:
                client = storage.Client()
            except Exception:
                client = storage.Client.create_anonymous_client()
            client._http.mount("https://", HTTPAdapter(pool_connections=32, pool_maxsize=32))
        except Exception:
            client = None
        _GCS_CLIENT_STATE["client"] = client
        _GCS_CLIENT_STATE["tried"] = True
        return client


@contextmanager
def open_large_binary_read(path, *, min_gcs_bytes=256 * 1024**2):
    """Stream large files directly from GCS when mounted via gcsfuse to avoid local emptyDir cache eviction."""
    p = Path(path)
    gcs_stream = None
    loc = gcsfuse_blob_location(p, min_bytes=min_gcs_bytes)
    if loc is not None:
        bucket_name, object_key, expected_size = loc
        try:
            client = _shared_gcs_client()
            if client is not None:
                blob = client.bucket(bucket_name).get_blob(object_key)
                if blob is not None and blob.size == expected_size:
                    gcs_stream = blob.open("rb", chunk_size=32 * 1024**2)
        except Exception:
            if gcs_stream is not None:
                try:
                    gcs_stream.close()
                except Exception:
                    pass
                gcs_stream = None
    if gcs_stream is not None:
        try:
            yield gcs_stream
        finally:
            gcs_stream.close()
        return
    with p.open("rb") as stream:
        yield stream


def sha256(path):
    result = hashlib.sha256()
    with open_large_binary_read(path) as stream:
        for block in iter(lambda: stream.read(8 * 1024**2), b""):
            result.update(block)
    return result.hexdigest()


def checked_directory_links(root, directory_links):
    """Only explicitly registered teacher directories may live on another disk."""
    root = Path(root)
    if not isinstance(directory_links, dict):
        raise ValueError("Invalid asset directory_links mapping")
    for relative, destination in directory_links.items():
        parts = Path(relative).parts
        if root.name != "models" or len(parts) != 2 or parts[0] != "teacher_models" or parts[1] in (".", ".."):
            raise ValueError(f"Invalid teacher directory link: {relative}")
        target = Path(destination)
        if not target.is_absolute() or target.resolve() != target or not target.is_dir():
            raise ValueError(f"Missing/noncanonical teacher link target: {target}")
        if target.is_relative_to(root.resolve()) or root.resolve().is_relative_to(target):
            raise ValueError(f"Teacher link target must be outside the asset directory: {target}")
        link = root / relative
        if not link.is_symlink() or link.resolve() != target:
            raise ValueError(f"Teacher directory link differs from manifest: {link}")
    return directory_links


def files_under(root, directory_links=None):
    root = Path(root)
    if root.is_symlink() or not root.is_dir():
        raise ValueError(f"Expected a regular asset directory: {root}")
    links = checked_directory_links(root, {} if directory_links is None else directory_links)
    manifest_file = root / "manifest.json"

    def walk(directory):
        with os.scandir(directory) as it:
            entries = sorted(it, key=lambda e: e.name)
        for entry in entries:
            path = Path(entry.path)
            is_link = entry.is_symlink()
            if is_link and path.relative_to(root).as_posix() not in links:
                raise ValueError(f"Unregistered asset symlink: {path}")
            if entry.is_dir(follow_symlinks=is_link):
                yield from walk(path)
            elif (
                entry.is_file(follow_symlinks=is_link)
                and path != manifest_file
                and entry.name != ".DS_Store"
                and not entry.name.endswith(".lock")
            ):
                if entry.name.endswith((".part", ".tmp")):
                    raise ValueError(f"Incomplete asset: {path}")
                yield path

    yield from walk(root)


def write_manifest(root, directory_links=None):
    root = Path(root)
    target = root / "manifest.json"
    if directory_links is None:
        directory_links = json.loads(target.read_text()).get("directory_links", {}) if target.exists() else {}
    paths = list(files_under(root, directory_links))

    def _hash_one(path):
        before = path.stat()
        digest = sha256(path)
        after = path.stat()
        if (before.st_size, before.st_mtime_ns) != (after.st_size, after.st_mtime_ns):
            raise RuntimeError(f"Asset changed during inventory: {path}")
        return {"path": path.relative_to(root).as_posix(), "bytes": before.st_size, "sha256": digest}

    if len(paths) > 1:
        with ThreadPoolExecutor(max_workers=min(_io_workers(), len(paths))) as pool:
            rows = list(pool.map(_hash_one, paths))
    else:
        rows = [_hash_one(p) for p in paths]
    value = {"schema_version": 1, "asset_root": root.name, "files": rows,
             "file_count": len(rows), "bytes": sum(row["bytes"] for row in rows)}
    if directory_links:
        value["directory_links"] = directory_links
    temporary = target.with_suffix(".json.tmp")
    temporary.write_text(json.dumps(value, indent=2) + "\n")
    temporary.replace(target)
    return {key: value[key] for key in ("asset_root", "file_count", "bytes")}


def verify_manifest(root):
    root = Path(root)
    manifest = root / "manifest.json"
    value = json.loads(manifest.read_text())
    if value.get("schema_version") != 1 or value.get("asset_root") != root.name:
        raise ValueError(f"Invalid asset manifest: {manifest}")
    # Validate traversal first, before opening any paths provided by the manifest.
    actual = {path.relative_to(root).as_posix() for path in files_under(root, value.get("directory_links", {}))}
    expected = set()
    to_check = []
    for row in value["files"]:
        relative = Path(row["path"])
        rel_str = relative.as_posix()
        if relative.is_absolute() or ".." in relative.parts or rel_str in expected:
            raise ValueError(f"Invalid/duplicate manifest path: {relative}")
        expected.add(rel_str)
        path = root / relative
        if rel_str not in actual:
            raise ValueError(f"Asset missing from validated directories: {path}")
        to_check.append((path, row))
    if actual != expected:
        raise ValueError(f"Asset inventory mismatch in {root}: missing={expected-actual}, extra={actual-expected}")

    def _verify_one(item):
        path, row = item
        if path.stat().st_size != row["bytes"] or sha256(path) != row["sha256"]:
            raise ValueError(f"Asset checksum mismatch: {path}")

    if len(to_check) > 1:
        with ThreadPoolExecutor(max_workers=min(_io_workers(), len(to_check))) as pool:
            list(pool.map(_verify_one, to_check))
    else:
        for item in to_check:
            _verify_one(item)
    return {"asset_root": root.name, "files": len(expected), "manifest_sha256": sha256(manifest), "ok": True}
