import hashlib
import importlib.util
import io
import json
from pathlib import Path
import tarfile
import zipfile

import pytest


@pytest.fixture
def preparer():
    path = Path(__file__).resolve().parents[2] / 'scripts/prepare_assets.py'
    spec = importlib.util.spec_from_file_location('prepare_assets', path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def inventory(path, content):
    return {'path': path, 'bytes': len(content), 'sha256': hashlib.sha256(content).hexdigest()}


def test_zip_rebuild_is_idempotent_and_rejects_corrupt_existing_data(preparer, tmp_path):
    archive = tmp_path / 'source.zip'
    with zipfile.ZipFile(archive, 'w') as z:
        z.writestr('train/first.txt', b'original')
        z.writestr('unneeded.txt', b'ignored')
    rows = [inventory('train/first.txt', b'original')]
    out = tmp_path / 'data'
    preparer.extract_expected_zip(archive, out, rows)
    preparer.extract_expected_zip(archive, out, rows)
    assert not preparer.verify_tree(out, rows)
    assert not (out / 'unneeded.txt').exists()
    (out / 'train/first.txt').write_bytes(b'modified')
    with pytest.raises(ValueError, match='checksum'):
        preparer.extract_expected_zip(archive, out, rows)


def test_zip_cannot_write_outside_destination(preparer, tmp_path):
    archive = tmp_path / 'evil.zip'
    with zipfile.ZipFile(archive, 'w') as z:
        z.writestr('../outside', b'x')
    with pytest.raises(ValueError, match='Invalid asset path'):
        preparer.extract_expected_zip(archive, tmp_path / 'out', [])
    assert not (tmp_path / 'outside').exists()


def test_partial_tree_resume_does_not_redownload_completed_archives(preparer, tmp_path, monkeypatch):
    target = tmp_path / 'data/alfworld/train'
    target.mkdir(parents=True)
    (target / 'traj_data.json').write_bytes(b'{}')
    lock = {'trees': {'alfworld': [inventory('train/traj_data.json', b'{}'), inventory('logic/alfred.pddl', b'logic')]},
            'downloads': [{'id': 'json_2.1.1_json.zip', 'group': 'alfworld', 'archive': True},
                          {'id': 'logic', 'group': 'alfworld', 'path': 'data/alfworld/logic/alfred.pddl'}]}
    def download(root, row):
        assert row['id'] == 'logic'
        path = root / row['path']
        path.parent.mkdir(parents=True)
        path.write_bytes(b'logic')
        return path
    monkeypatch.setattr(preparer, 'download_entry', download)
    preparer.prepare_tree(tmp_path, lock, 'alfworld')
    assert (tmp_path / 'data/alfworld/logic/alfred.pddl').read_bytes() == b'logic'


def test_teacher_source_gap_cannot_silently_use_pretrained(preparer, tmp_path):
    spec = {'destination': 'models/teacher', 'url_prefix': None,
            'files': [inventory('weights', b'teacher')]}
    with pytest.raises(RuntimeError, match='No verified network source'):
        preparer.prepare_teachers(tmp_path, {'teachers': {'math': spec}}, {})
    (tmp_path / 'models/teacher').mkdir(parents=True)
    (tmp_path / 'models/teacher/weights').write_bytes(b'teacher')
    preparer.prepare_teachers(tmp_path, {'teachers': {'math': spec}}, {})


def test_corpus_build_preserves_archive_order_without_hf_cache(preparer, tmp_path, monkeypatch):
    from datasets import load_from_disk
    monkeypatch.setenv('HF_HUB_OFFLINE', '1')
    monkeypatch.setenv('HF_DATASETS_OFFLINE', '1')
    (tmp_path / 'data/raw/searchqa').mkdir(parents=True)
    (tmp_path / 'tmp/prepare').mkdir(parents=True)
    content = b'{"id":"z","contents":"first"}\n{"id":"a","contents":"second"}\n'
    with tarfile.open(tmp_path / 'data/raw/searchqa/wiki-18.tar', 'w') as archive:
        info = tarfile.TarInfo('original/path/wiki_dump.jsonl')
        info.size = len(content)
        archive.addfile(info, io.BytesIO(content))
    preparer.build_corpus(tmp_path, expected_rows=2)
    preparer.build_corpus(tmp_path, expected_rows=2)
    corpus = load_from_disk(str(tmp_path / 'data/searchR1/corpus_arrow'))
    assert list(corpus['id']) == ['z', 'a']
    assert list(corpus['contents']) == ['first', 'second']
    assert list((tmp_path / 'tmp/prepare').iterdir()) == []


def test_http_resume_and_checksum_before_publish(preparer, tmp_path, monkeypatch):
    import requests
    target = tmp_path / 'weights'
    (tmp_path / 'weights.part').write_bytes(b'abc')
    class Response:
        status_code = 206
        headers = {'Content-Range': 'bytes 3-5/6', 'Content-Length': '3'}
        def __enter__(self): return self
        def __exit__(self, *args): pass
        def raise_for_status(self): pass
        def iter_content(self, chunk_size): yield b'def'
    def get(url, **kwargs):
        assert kwargs['headers']['Range'] == 'bytes=3-'
        assert not target.exists()
        return Response()
    monkeypatch.setattr(requests, 'get', get)
    preparer.fetch('https://example.test/file', target, expected_size=6,
                   expected_sha=hashlib.sha256(b'abcdef').hexdigest())
    assert target.read_bytes() == b'abcdef'
    with pytest.raises(ValueError, match='mismatch'):
        preparer.fetch('https://example.test/file', target, expected_size=7)


def test_bad_download_never_published(preparer, tmp_path, monkeypatch):
    import requests
    class Response:
        status_code = 200
        headers = {'Content-Length': '3'}
        def __enter__(self): return self
        def __exit__(self, *args): pass
        def raise_for_status(self): pass
        def iter_content(self, chunk_size): yield b'bad'
    monkeypatch.setattr(requests, 'get', lambda *a, **kw: Response())
    target = tmp_path / 'asset'
    with pytest.raises(ValueError, match='SHA256'):
        preparer.fetch('https://example.test/file', target, expected_size=3,
                       expected_sha=hashlib.sha256(b'yes').hexdigest())
    assert not target.exists()


def test_compressed_release_validates_uncompressed_bytes(preparer, tmp_path, monkeypatch):
    import gzip
    content = b'{"task_id":"HumanEval/0"}\n'
    def fetch(url, path, **kwargs):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(gzip.compress(content))
        return path
    monkeypatch.setattr(preparer, 'fetch', fetch)
    row = {**inventory('data/evalplus/release.jsonl', content), 'id': 'release',
           'urls': ['https://example.test/release.jsonl.gz'], 'compression': 'gzip'}
    output = preparer.download_entry(tmp_path, row)
    assert output.read_bytes() == content
    assert list((tmp_path / 'tmp/prepare/downloads').iterdir()) == []


def test_normalized_provenance_moves_with_data(tmp_path, monkeypatch):
    from opd.benchmarks import datasets
    import pyarrow.parquet as pq
    monkeypatch.setitem(datasets.SOURCES, 'gsm8k', ('test/repo', 'fixed', ['test.jsonl'], 1))
    raw = tmp_path / 'data/raw/hf/test/repo/fixed/test.jsonl'
    raw.parent.mkdir(parents=True)
    raw.write_text('{"question":"1+1?","answer":"2"}\n')
    output = datasets.prepare_dataset(tmp_path, 'gsm8k')
    manifest = json.loads(output.with_suffix('.manifest.json').read_text())
    assert manifest['sources'][0]['local_path'] == raw.relative_to(tmp_path).as_posix()
    assert pq.read_table(output).num_rows == 1


def test_math_rebuild_preserves_existing_task_identity():
    from opd.benchmarks.datasets import normalize
    row = {'prompt': [{'role': 'user', 'content': '1 + 1?'}]}
    assert normalize('math', row, 17, train=True)['task_id'] == '17'


def test_failed_normalization_does_not_publish_partial_pool(tmp_path, monkeypatch):
    from opd.benchmarks import datasets
    monkeypatch.setitem(datasets.SOURCES, 'gsm8k', ('test/repo', 'fixed', ['test.jsonl'], 2))
    raw = tmp_path / 'data/raw/hf/test/repo/fixed/test.jsonl'
    raw.parent.mkdir(parents=True)
    raw.write_text('{"question":"1+1?","answer":"2"}\n')
    with pytest.raises(ValueError, match='expected complete pool'):
        datasets.prepare_dataset(tmp_path, 'gsm8k')
    assert not (tmp_path / 'data/mopd/eval/gsm8k.parquet').exists()
    assert not list((tmp_path / 'data/mopd/eval').glob('*.part'))


def test_cache_cleanup_preserves_unknown_content_and_refuses_active_jobs(tmp_path, monkeypatch):
    path = Path(__file__).resolve().parents[2] / 'scripts/clean_runtime_cache.py'
    spec = importlib.util.spec_from_file_location('clean_runtime_cache', path)
    cleaner = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(cleaner)
    for name in ('triton', 'config'):
        (tmp_path / 'cache' / name).mkdir(parents=True)
        (tmp_path / 'cache' / name / 'file').write_text('keep unless disposable')
    monkeypatch.setattr(cleaner, 'active_users', lambda root: [123])
    with pytest.raises(RuntimeError, match='123'):
        cleaner.clean(tmp_path, True)
    assert (tmp_path / 'cache/triton/file').exists()
    monkeypatch.setattr(cleaner, 'active_users', lambda root: [])
    cleaner.clean(tmp_path, False)
    assert (tmp_path / 'cache/triton/file').exists()
    report = cleaner.clean(tmp_path, True)
    assert not (tmp_path / 'cache/triton').exists()
    assert (tmp_path / 'cache/config/file').exists()
    assert report['preserved'] == ['config']
