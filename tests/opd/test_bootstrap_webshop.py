"""Exercise real independent copies without touching production assets."""

import importlib.util
import json
from pathlib import Path

import pytest


spec = importlib.util.spec_from_file_location(
    "webshop_assets", Path(__file__).resolve().parents[2] / "bootstrap/webshop_assets.py")
assets = importlib.util.module_from_spec(spec)
spec.loader.exec_module(assets)


@pytest.fixture
def fixture_assets(tmp_path):
    root, source = tmp_path / "project", tmp_path / "source"
    root.mkdir()
    (source / "data").mkdir(parents=True)
    (source / "search_engine/indexes").mkdir(parents=True)
    (source / "data/items_shuffle_1000.json").write_text(json.dumps([{"asin": f"item{i}"} for i in range(1000)]))
    for name in assets.CATALOG_FILES[:2]:
        (source / "data" / name).write_text('{"fixture": true}')
    (source / "search_engine/indexes/segments_1").write_bytes(b"fixture final segment")
    (source / "search_engine/indexes/_0.si").write_bytes(b"fixture index data")
    (source / "README.md").write_text("source code must not be copied")
    (source / "data/download.zip").write_bytes(b"redundant download must not be copied")
    return root, source


def snapshot(directory):
    return {str(path.relative_to(directory)): (path.stat().st_size, path.stat().st_mtime_ns, assets._digest(path))
            for path in directory.rglob("*") if path.is_file()}


def test_real_copy_then_reuse_without_source_preserves_all_files(fixture_assets):
    root, source = fixture_assets
    before_source = snapshot(source)
    result = assets.copy_webshop(root, source)
    assert result["action"] == "copied"
    assert result["file_count"] == 5
    assert snapshot(source) == before_source
    destination = root / "data/webshop"
    assert not (destination / "README.md").exists()
    assert not (destination / "download.zip").exists()
    for row in json.loads((destination / "manifest.json").read_text())["files"]:
        path = destination / row["path"]
        assert path.is_file() and not path.is_symlink() and path.stat().st_nlink == 1
    before_destination = snapshot(destination)
    reused = assets.copy_webshop(root, root / "old-source-unavailable")
    assert reused["action"] == "reused"
    assert snapshot(destination) == before_destination


def test_reuse_preserves_existing_manifest_fields_and_bytes(fixture_assets):
    root, source = fixture_assets
    assets.copy_webshop(root, source)
    manifest = root / "data/webshop/manifest.json"
    value = json.loads(manifest.read_text())
    value["existing_evidence"] = {"keep": "verbatim"}
    manifest.write_text(json.dumps(value, indent=4) + "\n")
    before = manifest.read_bytes(), manifest.stat().st_mtime_ns
    assets.copy_webshop(root, root / "missing-source")
    assert (manifest.read_bytes(), manifest.stat().st_mtime_ns) == before


def test_reuse_rejects_same_size_corruption(fixture_assets):
    root, source = fixture_assets
    assets.copy_webshop(root, source)
    target = root / "data/webshop/indexes/_0.si"
    target.write_bytes(b"x" * target.stat().st_size)
    with pytest.raises(RuntimeError, match="differs from verified manifest"):
        assets.copy_webshop(root, source)
    assert target.read_bytes().startswith(b"x")


def test_existing_unverified_destination_is_never_overwritten(fixture_assets):
    root, source = fixture_assets
    destination = root / "data/webshop"
    destination.mkdir(parents=True)
    marker = destination / "keep.txt"
    marker.write_text("keep")
    with pytest.raises(RuntimeError, match="Refusing to overwrite"):
        assets.copy_webshop(root, source)
    assert marker.read_text() == "keep"


def test_missing_verified_file_fails_without_partial_repair(fixture_assets):
    root, source = fixture_assets
    assets.copy_webshop(root, source)
    missing = root / "data/webshop/indexes/_0.si"
    missing.unlink()
    with pytest.raises(FileNotFoundError):
        assets.copy_webshop(root, source)
    assert not missing.exists()


def test_project_internal_symlink_ancestor_is_rejected(fixture_assets):
    root, source = fixture_assets
    (root / "other").mkdir()
    (root / "data").symlink_to(root / "other", target_is_directory=True)
    with pytest.raises(RuntimeError, match="symlink component"):
        assets.copy_webshop(root, source)
    assert not list((root / "other").iterdir())


def test_manifest_path_escape_is_rejected(fixture_assets):
    root, source = fixture_assets
    assets.copy_webshop(root, source)
    manifest = root / "data/webshop/manifest.json"
    value = json.loads(manifest.read_text())
    value["files"][0]["path"] = "../escape"
    manifest.write_text(json.dumps(value))
    with pytest.raises(RuntimeError, match="Invalid or duplicate"):
        assets.copy_webshop(root, source)


def test_report_only_never_copies_missing_assets(fixture_assets):
    root, _ = fixture_assets
    with pytest.raises(FileNotFoundError):
        assets.verify_webshop(root)
    assert not (root / "data/webshop").exists()
