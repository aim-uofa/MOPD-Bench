import importlib.util
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

import pytest

from opd.runtime import CODE_ROOT, FILE_ENVIRONMENT, PROJECT_ROOT


def load_bootstrap(name):
    spec = importlib.util.spec_from_file_location(name, CODE_ROOT / "bootstrap" / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_asset_manifest_survives_move_and_rejects_same_size_corruption(tmp_path):
    assets = load_bootstrap("portable_assets")
    source = tmp_path / "before/data"
    source.mkdir(parents=True)
    (source / "sample.jsonl").write_text('{"id": 1}\n')
    assets.write_manifest(source)
    moved = tmp_path / "elsewhere/data"
    moved.parent.mkdir()
    source.rename(moved)
    assert assets.verify_manifest(moved)["ok"]
    (moved / "sample.jsonl").write_text('{"id": 2}\n')
    with pytest.raises(ValueError, match="checksum mismatch"):
        assets.verify_manifest(moved)


def test_inventory_rejects_path_escape(tmp_path):
    assets = load_bootstrap("portable_assets")
    root = tmp_path / "data"
    root.mkdir()
    (root / "manifest.json").write_text(json.dumps({"schema_version": 1, "asset_root": "data",
        "files": [{"path": "../outside", "bytes": 1, "sha256": "x"}]}))
    with pytest.raises(ValueError, match="Invalid/duplicate"):
        assets.verify_manifest(root)


def test_manifest_survives_transfer_without_finder_metadata(tmp_path):
    assets = load_bootstrap("portable_assets")
    root = tmp_path / "data"
    nested = root / "nltk/tokenizers/punkt"
    nested.mkdir(parents=True)
    (nested / "english.pickle").write_bytes(b"tokenizer fixture")
    metadata_paths = [root / ".DS_Store", nested / ".DS_Store"]
    for path in metadata_paths:
        path.write_bytes(b"Finder metadata")
    summary = assets.write_manifest(root)
    assert summary["file_count"] == 1
    assert summary["bytes"] == len(b"tokenizer fixture")
    assert assets.verify_manifest(root)["ok"]
    for path in metadata_paths:
        path.unlink()  # The uploader excludes these files from the transferred tree.
    assert assets.verify_manifest(root)["ok"]
    (nested / "unexpected.json").write_text("{}")
    with pytest.raises(ValueError, match="inventory mismatch"):
        assets.verify_manifest(root)


@pytest.mark.parametrize('damage', ['contents', 'retarget', 'missing_target', 'nested_link', 'extra_file'])
def test_registered_teacher_links_are_verified(tmp_path, damage):
    assets = load_bootstrap('portable_assets')
    root = tmp_path / 'models'
    link = root / 'teacher_models/teacher'
    link.parent.mkdir(parents=True)
    target = tmp_path / 'external/teacher'
    target.mkdir(parents=True)
    (target / 'weights').write_bytes(b'good')
    link.symlink_to(target, target_is_directory=True)
    with pytest.raises(ValueError, match='Unregistered asset symlink'):
        assets.write_manifest(root)
    assets.write_manifest(root, directory_links={'teacher_models/teacher': str(target)})
    assert assets.verify_manifest(root)['ok']
    assets.write_manifest(root)  # Export preserves the allowed link without accepting new links.
    assert assets.verify_manifest(root)['ok']
    if damage == 'contents':
        (target / 'weights').write_bytes(b'evil')
    elif damage == 'retarget':
        other = tmp_path / 'other'
        shutil.copytree(target, other)
        link.unlink()
        link.symlink_to(other, target_is_directory=True)
    elif damage == 'missing_target':
        target.rename(target.with_name('moved'))
    elif damage == 'nested_link':
        (target / 'nested').symlink_to(tmp_path, target_is_directory=True)
    else:
        (target / 'extra').write_text('unexpected')
    with pytest.raises(ValueError):
        assets.verify_manifest(root)


def test_data_manifest_cannot_register_external_links(tmp_path):
    assets = load_bootstrap('portable_assets')
    root = tmp_path / 'data'
    root.mkdir()
    with pytest.raises(ValueError, match='Invalid teacher directory link'):
        assets.write_manifest(root, directory_links={'teacher_models/teacher': str(tmp_path / 'outside')})


def test_webshop_verification_survives_project_move(tmp_path):
    assets = load_bootstrap("webshop_assets")
    root = tmp_path / "before"
    shutil.copytree(PROJECT_ROOT / "data/webshop", root / "data/webshop")
    moved = tmp_path / "after"
    root.rename(moved)
    assert assets.verify_webshop(moved)["product_count"] == 1000


def test_offline_missing_download_never_connects(tmp_path, monkeypatch):
    from opd.benchmarks.datasets import download
    import requests
    monkeypatch.setenv("AGENTIC_OPD_OFFLINE", "1")
    monkeypatch.setattr(requests, "get", lambda *a, **k: pytest.fail("Unexpected network access"))
    with pytest.raises(FileNotFoundError, match="Offline asset missing"):
        download("https://invalid.example/data", tmp_path / "missing.jsonl")


def test_evalplus_and_corpus_load_with_empty_cache_after_relocation(tmp_path, project_jvm):
    from datasets import Dataset
    root = tmp_path / "new root"
    project_jvm(root)
    shutil.copytree(PROJECT_ROOT / "data/evalplus", root / "data/evalplus")
    Dataset.from_dict({"id": ["z", "a"], "contents": ["last", "first"]}).save_to_disk(
        str(root / "data/searchR1/corpus_arrow"))
    script = r'''
import os, socket, sys
from pathlib import Path
from opd.runtime import configure_paths, FILE_ENVIRONMENT
root = configure_paths(sys.argv[1])
def denied(*args, **kwargs):
    raise AssertionError("Unexpected network access")
socket.socket.connect = denied
from evalplus.data import get_human_eval_plus, get_mbpp_plus
assert len(get_human_eval_plus()) == 164
assert len(get_mbpp_plus()) == 378
from examples.search.retriever.retrieval_server import load_corpus
corpus = load_corpus(str(root / "data/searchR1/corpus_arrow"))
assert corpus["id"][:] == ["z", "a"]
assert corpus["contents"][:] == ["last", "first"]
assert not list((root / "cache/huggingface/datasets").rglob("*.arrow"))
assert all(Path(os.environ[key]) == root / value for key, value in FILE_ENVIRONMENT.items())
'''
    subprocess.run([sys.executable, "-B", "-c", script, str(root)], check=True, timeout=60,
                   env=dict(os.environ, CUDA_VISIBLE_DEVICES="", PYTHONPATH=str(CODE_ROOT)))


def test_bootstrap_propagates_evalplus_file_paths_to_workers(tmp_path, monkeypatch, project_jvm):
    import tempfile
    from opd.runtime import configure_paths, ray_environment
    monkeypatch.setattr(os, "environ", dict(os.environ))
    monkeypatch.setattr(tempfile, "tempdir", tempfile.tempdir)
    project_jvm(tmp_path)
    configure_paths(tmp_path)
    for key, suffix in FILE_ENVIRONMENT.items():
        assert ray_environment()[key] == str(tmp_path / suffix)
    assert ray_environment()["HF_HUB_OFFLINE"] == "1"


def test_single_host_vllm_ip_needs_no_network_probe(monkeypatch):
    import socket
    from opd.runtime import _CONTROL_ENVIRONMENT
    from vllm.utils.network_utils import get_ip
    monkeypatch.setenv("VLLM_HOST_IP", _CONTROL_ENVIRONMENT["VLLM_HOST_IP"])
    monkeypatch.setattr(socket.socket, "connect", lambda *a, **k: pytest.fail("Unexpected IP route probe"))
    assert get_ip() == "127.0.0.1"


def test_missing_nltk_resources_fail_before_upstream_download(tmp_path, monkeypatch):
    from opd.benchmarks.grading import load_if_evaluator
    monkeypatch.setenv("AGENTIC_OPD_OFFLINE", "1")
    monkeypatch.setenv("NLTK_DATA", str(tmp_path / "missing"))
    with pytest.raises(FileNotFoundError, match="Offline NLTK resource missing"):
        load_if_evaluator(tmp_path)
