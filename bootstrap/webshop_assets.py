"""Copy only WebShop's final 1k catalog and Lucene assets; verify before reuse."""

import hashlib
import json
from pathlib import Path
import shutil
import stat
import subprocess


CATALOG_FILES = ("items_human_ins.json", "items_ins_v2_1000.json", "items_shuffle_1000.json")


def _digest(path):
    result = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            result.update(block)
    return result.hexdigest()


def _contained(path, root):
    if not path.is_relative_to(root) or not path.resolve().is_relative_to(root):
        raise RuntimeError(f"WebShop destination must stay inside project without symlinks: {path}")
    for ancestor in (path, *path.parents):
        if ancestor == root:
            break
        if ancestor.is_symlink():
            raise RuntimeError(f"WebShop destination has a symlink component: {ancestor}")


def _regular(path):
    metadata = path.lstat()
    if not stat.S_ISREG(metadata.st_mode) or metadata.st_nlink not in (0, 1):
        raise RuntimeError(f"WebShop asset must be an independent regular file: {path}")
    return metadata


def _verify(destination, project_root):
    """Validate the independent manifest without reading or changing old assets."""
    _contained(destination, project_root)
    manifest_path = destination / "manifest.json"
    _regular(manifest_path)
    manifest = json.loads(manifest_path.read_text())
    if (manifest.get("benchmark") != "webshop" or manifest.get("profile") != "small"
            or manifest.get("product_count") != 1000
            or manifest.get("runtime_asset_root") != "data/webshop"):
        raise RuntimeError(f"WebShop manifest identity mismatch: {manifest_path}")
    rows = manifest.get("files")
    if not isinstance(rows, list) or not rows:
        raise RuntimeError(f"WebShop manifest has no file inventory: {manifest_path}")
    expected = set()
    for row in rows:
        relative = Path(row["path"])
        if relative.is_absolute() or ".." in relative.parts or str(relative) in expected:
            raise RuntimeError(f"Invalid or duplicate WebShop inventory path: {relative}")
        if str(relative) not in CATALOG_FILES and (len(relative.parts) != 2 or relative.parts[0] != "indexes"):
            raise RuntimeError(f"Unexpected WebShop runtime asset: {relative}")
        expected.add(str(relative))
        path = destination / relative
        _contained(path, project_root)
        metadata = _regular(path)
        if metadata.st_size != row["bytes"] or _digest(path) != row["sha256"]:
            raise RuntimeError(f"WebShop asset differs from verified manifest: {path}")
    actual = set()
    for path in destination.rglob("*"):
        _contained(path, project_root)
        if path.is_file() and path != manifest_path:
            actual.add(str(path.relative_to(destination)))
    if actual != expected or not set(CATALOG_FILES).issubset(expected):
        raise RuntimeError(f"WebShop inventory does not match destination files: {destination}")
    if not any(Path(name).name.startswith("segments_") for name in expected if name.startswith("indexes/")):
        raise RuntimeError(f"WebShop Lucene index has no segments file: {destination}")
    products = json.loads((destination / "items_shuffle_1000.json").read_text())
    if not isinstance(products, list) or len(products) != 1000:
        raise RuntimeError(f"WebShop catalog must contain exactly 1000 products: {destination}")
    for name in CATALOG_FILES:
        json.loads((destination / name).read_text())
    return {"benchmark": "webshop", "product_count": 1000, "file_count": len(rows),
            "bytes": sum(row["bytes"] for row in rows),
            "manifest": str(project_root / "data/webshop/manifest.json"),
            "manifest_sha256": _digest(manifest_path), "verification": "all asset SHA256 values match manifest"}


def copy_webshop(project_root, source=None):
    """Create a verified copy or reuse it unchanged; refuse unverified targets.

    The existing data/webshop/manifest.json schema and content are preserved on
    reuse. The portable top-level data manifest is maintained by the exporter.
    A failed copy leaves isolated staging evidence and is not silently retried.
    """
    root = Path(project_root).resolve()
    destination = root / "data/webshop"
    _contained(destination, root)
    if destination.exists():
        if not (destination / "manifest.json").is_file():
            raise RuntimeError(f"Refusing to overwrite unverified WebShop destination: {destination}")
        return {**_verify(destination, root), "action": "reused"}

    if source is None:
        raise FileNotFoundError(f"Copy the portable data/webshop assets to {destination}")
    source = Path(source).resolve(strict=True)
    pairs = [(Path(name), source / "data" / name) for name in CATALOG_FILES]
    index = source / "search_engine/indexes"
    if not index.is_dir() or index.is_symlink():
        raise RuntimeError(f"Missing regular WebShop final index directory: {index}")
    pairs.extend((Path("indexes") / path.name, path) for path in sorted(index.iterdir()))
    if not any(relative.name.startswith("segments_") for relative, _ in pairs):
        raise RuntimeError(f"WebShop final index has no segments file: {index}")
    for _, path in pairs:
        _regular(path)
    total = sum(path.stat().st_size for _, path in pairs)
    if shutil.disk_usage(root).free < total + 8 * 1024**3:
        raise RuntimeError("Insufficient disk for WebShop assets plus 8 GiB reserve")
    stage = root / "tmp/bootstrap-assets/webshop"
    _contained(stage, root)
    if stage.exists():
        raise RuntimeError(f"Partial WebShop staging exists; inspect before rerunning: {stage}")
    stage.mkdir(parents=True)
    rows = []
    for relative, src in sorted(pairs):
        dst = stage / relative
        dst.parent.mkdir(parents=True, exist_ok=True)
        before = src.stat()
        expected = _digest(src)
        subprocess.run(["cp", "--reflink=auto", "--preserve=mode,timestamps", "--", str(src), str(dst)], check=True)
        copied = _regular(dst)
        after = src.stat()
        if (before.st_size, before.st_mtime_ns) != (after.st_size, after.st_mtime_ns):
            raise RuntimeError(f"WebShop source changed during copy: {src}")
        if copied.st_size != before.st_size or _digest(dst) != expected:
            raise RuntimeError(f"WebShop copy checksum mismatch: {src}")
        rows.append({"path": str(relative), "bytes": copied.st_size, "sha256": expected})
    manifest = {"benchmark": "webshop", "profile": "small", "product_count": 1000,
                "runtime_asset_root": "data/webshop", "copy_source": str(source),
                "copy_method": "cp --reflink=auto (regular files, no runtime symlinks)", "files": rows}
    (stage / "manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n")
    result = _verify(stage, root)
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.exists():
        raise RuntimeError(f"WebShop destination appeared during copy; refusing replacement: {destination}")
    stage.rename(destination)
    return {**result, "action": "copied"}


def verify_webshop(project_root):
    """Verify only an existing copy; used by the report-only setup phase."""
    root = Path(project_root).resolve()
    return {**_verify(root / "data/webshop", root), "action": "verified"}
