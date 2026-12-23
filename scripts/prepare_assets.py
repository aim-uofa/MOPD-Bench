#!/usr/bin/env python3
"""Download pinned assets and build runtime data."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import fcntl
import gzip
import hashlib
import io
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tarfile
import tempfile
import time
from urllib.parse import urlparse, quote
import zipfile

CODE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(CODE))
from bootstrap.portable_assets import open_large_binary_read, sha256, write_manifest, verify_manifest

DATA_GROUPS = ('alfworld', 'webshop', 'searchqa', 'nltk', 'evalplus', 'single-turn')
GROUPS = (*DATA_GROUPS, 'pretrained', 'teachers')


def _io_workers(default=32):
    raw = os.environ.get('OPD_ASSET_IO_WORKERS', '').strip()
    if raw.isdigit() and int(raw) > 0:
        return int(raw)
    return default


def _validated_relpath(relative):
    path = Path(relative)
    if path.is_absolute() or '..' in path.parts or not path.parts:
        raise ValueError(f'Invalid asset path: {relative}')
    return path


def contained(root, relative):
    path = _validated_relpath(relative)
    target = root / path
    root_resolved = root.resolve()
    if not target.resolve().is_relative_to(root_resolved):
        raise ValueError(f'Asset path escapes root: {target}')
    for parent in (target, *target.parents):
        if parent == root:
            break
        if parent.is_symlink():
            raise ValueError(f'Asset path contains a symlink: {parent}')
    return target


def matches(path, row):
    return (path.is_file() and path.stat().st_size == row['bytes']
            and (not row.get('sha256') or sha256(path) == row['sha256']))


def verify_tree(directory, rows):
    """Missing files permit resumption; existing corrupt files are never blessed.

    Uses batched os.scandir traversal + concurrent hashing so 18k+ small-file trees
    (e.g. ALFWorld) verify in seconds instead of hours on gcsfuse/NFS mounts.
    """
    directory = Path(directory)
    validated = [(_validated_relpath(row['path']).as_posix(), row) for row in rows]
    for anc in (directory, *directory.parents):
        if anc.is_symlink():
            raise ValueError(f'Asset path contains a symlink: {anc}')
        if anc.exists():
            break
    if not directory.exists():
        return [rel for rel, _ in validated]
    if not directory.is_dir():
        raise ValueError(f'Expected an asset directory: {directory}')

    present_sizes = {}

    def _scan(curr):
        with os.scandir(curr) as it:
            for entry in it:
                if entry.is_symlink():
                    raise ValueError(f'Asset path contains a symlink: {entry.path}')
                if entry.is_dir(follow_symlinks=False):
                    _scan(Path(entry.path))
                elif entry.is_file(follow_symlinks=False):
                    rel = Path(entry.path).relative_to(directory).as_posix()
                    present_sizes[rel] = entry.stat(follow_symlinks=False).st_size

    _scan(directory)
    missing = []
    to_hash = []
    for rel, row in validated:
        sz = present_sizes.get(rel)
        if sz is None:
            missing.append(rel)
        elif sz != row['bytes']:
            raise ValueError(f'Asset differs from source lock: {directory / rel}')
        elif row.get('sha256'):
            to_hash.append((directory / rel, row['sha256']))

    def _check_sha(item):
        p, expected_sha = item
        if sha256(p) != expected_sha:
            raise ValueError(f'Asset differs from source lock: {p}')

    if len(to_hash) > 1:
        with ThreadPoolExecutor(max_workers=min(_io_workers(32), len(to_hash))) as pool:
            list(pool.map(_check_sha, to_hash))
    else:
        for item in to_hash:
            _check_sha(item)
    return missing


def fetch(url, target, *, expected_size=None, expected_sha=None):
    """Atomic, bounded-retry, Range-resumable HTTP transfer, with content checks."""
    import requests
    if urlparse(url).scheme != 'https':
        raise ValueError(f'Expected an HTTPS source: {url}')
    target.parent.mkdir(parents=True, exist_ok=True)
    if target.exists():
        if ((expected_size is None or target.stat().st_size == expected_size)
                and (expected_sha is None or sha256(target) == expected_sha)):
            return target
        raise ValueError(f'Existing asset checksum/size mismatch: {target}')
    part = target.with_name(target.name + '.part')
    for attempt in range(8):
        offset = part.stat().st_size if part.exists() else 0
        headers = {'Accept-Encoding': 'identity'}
        if offset:
            headers['Range'] = f'bytes={offset}-'
        try:
            inline_hash = None
            with requests.get(url, headers=headers, stream=True, timeout=(20, 60)) as response:
                total = expected_size
                if response.status_code == 416 and response.headers.get('Content-Range') == f'bytes */{offset}':
                    total = offset if total is None else total
                else:
                    response.raise_for_status()
                    append = response.status_code == 206
                    if append:
                        content_range = response.headers.get('Content-Range', '')
                        if not content_range.startswith(f'bytes {offset}-'):
                            raise requests.ConnectionError('Server returned the wrong resumed range')
                        total = int(content_range.rsplit('/', 1)[1])
                    else:
                        offset = 0
                        if expected_sha:
                            inline_hash = hashlib.sha256()
                        if response.headers.get('Content-Length'):
                            total = int(response.headers['Content-Length'])
                    with part.open('ab' if append else 'wb') as stream:
                        for chunk in response.iter_content(4 * 1024**2):
                            if inline_hash is not None:
                                inline_hash.update(chunk)
                            stream.write(chunk)
                if total is not None and part.stat().st_size != total:
                    raise requests.ConnectionError(f'Incomplete body: {part}')
            if expected_size is not None and part.stat().st_size != expected_size:
                raise ValueError(f'Wrong source size (possibly an HTML error page): {url}')
            actual_sha = inline_hash.hexdigest() if inline_hash is not None else (sha256(part) if expected_sha else None)
            if expected_sha and actual_sha != expected_sha:
                raise ValueError(f'Wrong source SHA256: {url}')
            part.replace(target)
            return target
        except requests.RequestException:
            if attempt == 7:
                raise
            time.sleep(min(attempt + 1, 5))


def _try_official_upstream_fallback(root, row):
    """Build or fetch from official public upstream repos when a mirror URL is unavailable."""
    rid = row['id']
    target = contained(root, row['path'])
    target.parent.mkdir(parents=True, exist_ok=True)
    dl_dir = root / 'tmp/prepare/downloads'
    dl_dir.mkdir(parents=True, exist_ok=True)

    if rid in ('alfworld/logic/alfred.pddl', 'alfworld/logic/alfred.twl2'):
        fname = Path(rid).name
        try:
            import importlib.util
            spec = importlib.util.find_spec('alfworld')
            if spec and spec.origin:
                pkg_file = Path(spec.origin).parent / 'data/logic' / fname
                if pkg_file.is_file():
                    shutil.copy2(pkg_file, target)
                    if matches(target, row):
                        return target
                    target.unlink(missing_ok=True)
        except Exception:
            pass
        url = f'https://raw.githubusercontent.com/alfworld/alfworld/0.4.2/alfworld/data/logic/{fname}'
        tmp = dl_dir / f'upstream_{fname}'
        fetch(url, tmp, expected_size=row['bytes'], expected_sha=row['sha256'])
        tmp.replace(target)
        return target

    if rid == 'alfworld/detectors/mrcnn_alfred_objects_sep13_004.pth':
        url = 'https://github.com/alfworld/alfworld/releases/download/0.2.2/mrcnn_alfred_objects_sep13_004.pth'
        tmp = dl_dir / 'upstream_mrcnn_alfred_objects_sep13_004.pth'
        fetch(url, tmp, expected_size=row['bytes'], expected_sha=row['sha256'])
        tmp.replace(target)
        return target

    if rid == 'searchR1/e5_Flat.index':
        p_aa = dl_dir / 'wiki18_e5_part_aa'
        p_ab = dl_dir / 'wiki18_e5_part_ab'
        print('Download searchR1/e5_Flat.index from official PeterJinGo/wiki-18-e5-index (part_aa + part_ab)', flush=True)
        fetch('https://huggingface.co/datasets/PeterJinGo/wiki-18-e5-index/resolve/main/part_aa', p_aa)
        fetch('https://huggingface.co/datasets/PeterJinGo/wiki-18-e5-index/resolve/main/part_ab', p_ab)
        merged = dl_dir / 'wiki18_e5_Flat.index.merged'
        merge_hash = hashlib.sha256()
        total_written = 0
        with merged.open('wb') as out_f:
            for part_f in (p_aa, p_ab):
                with open_large_binary_read(part_f) as in_f:
                    for block in iter(lambda: in_f.read(16 * 1024**2), b''):
                        merge_hash.update(block)
                        out_f.write(block)
                        total_written += len(block)
        if total_written != row['bytes'] or (row.get('sha256') and merge_hash.hexdigest() != row['sha256']):
            raise ValueError('Concatenated PeterJinGo/wiki-18-e5-index parts differed from expected SHA256/bytes')
        merged.replace(target)
        p_aa.unlink(missing_ok=True)
        p_ab.unlink(missing_ok=True)
        return target

    if rid == 'raw/searchqa/wiki-18.tar':
        gz_tmp = dl_dir / 'wiki-18.jsonl.gz'
        unpacked = dl_dir / 'wiki-18.tar.unpacked'
        print('Download raw/searchqa/wiki-18.tar from official PeterJinGo/wiki-18-corpus (wiki-18.jsonl.gz)', flush=True)
        fetch('https://huggingface.co/datasets/PeterJinGo/wiki-18-corpus/resolve/main/wiki-18.jsonl.gz', gz_tmp)
        with open_large_binary_read(gz_tmp) as raw_gz, gzip.GzipFile(fileobj=raw_gz, mode='rb') as src_f, unpacked.open('wb') as dst_f:
            shutil.copyfileobj(src_f, dst_f, 16 * 1024**2)
        if not unpacked.is_file() or unpacked.stat().st_size == 0:
            raise ValueError('Unpacked PeterJinGo/wiki-18-corpus archive is empty')
        unpacked.replace(target)
        gz_tmp.unlink(missing_ok=True)
        return target

    if rid in ('searchR1_processed_direct/train.parquet', 'searchR1_processed_direct/test.parquet'):
        out_dir = root / 'data/searchR1_processed_direct'
        print(f'Build {rid} from official PeterJinGo/nq_hotpotqa_train via preprocess_search_r1_dataset.py', flush=True)
        subprocess.run(
            [
                sys.executable,
                str(CODE / 'examples/data_preprocess/preprocess_search_r1_dataset.py'),
                '--hf_repo_id', 'PeterJinGo/nq_hotpotqa_train',
                '--local_dir', str(out_dir),
            ],
            check=True,
        )
        if not target.is_file() or target.stat().st_size == 0:
            raise RuntimeError(f'Failed to build {target} from PeterJinGo/nq_hotpotqa_train')
        return target

    return None


def download_entry(root, row):
    target = contained(root, row['path'])
    if target.exists():
        if row['id'] in ('searchR1_processed_direct/train.parquet', 'searchR1_processed_direct/test.parquet', 'raw/searchqa/wiki-18.tar'):
            if matches(target, row) or (row['id'] != 'raw/searchqa/wiki-18.tar' and target.stat().st_size > 0) or (row['id'] == 'raw/searchqa/wiki-18.tar' and target.stat().st_size > 10**9):
                return target
        if not matches(target, row):
            raise ValueError(f'Existing asset differs from lock: {target}')
        return target
    errors = []
    urls = [] if os.environ.get('OPD_PREFER_OFFICIAL_UPSTREAM') == '1' else list(row['urls'])
    for i, url in enumerate(urls):
        # Separate partial bodies for different mirrors; never concatenate them.
        temporary = root / 'tmp/prepare/downloads' / (hashlib.sha256(url.encode()).hexdigest() + '.download')
        try:
            print(f'Download {row["id"]} (source {i + 1})', flush=True)
            if row.get('compression') == 'gzip':
                fetch(url, temporary)
                output = temporary.with_suffix('.unpacked')
                with gzip.open(temporary, 'rb') as source, output.open('wb') as sink:
                    shutil.copyfileobj(source, sink, 8 * 1024**2)
                if not matches(output, row):
                    raise ValueError(f'Uncompressed source checksum mismatch: {url}')
            else:
                output = fetch(url, temporary, expected_size=row['bytes'], expected_sha=row['sha256'])
            target.parent.mkdir(parents=True, exist_ok=True)
            output.replace(target)
            if temporary.exists() and temporary != target:
                temporary.unlink()
            return target
        except Exception as error:
            errors.append(f'{url}: {error}')
    try:
        rebuilt = _try_official_upstream_fallback(root, row)
        if rebuilt is not None:
            return rebuilt
    except Exception as error:
        errors.append(f'official_upstream_fallback: {error}')
    raise RuntimeError('All sources failed for ' + row['id'] + '\n' + '\n'.join(errors))


def extract_expected_zip(archive, target, rows, *, only_relpaths=None):
    """Extract only locked regular files; ignore irrelevant upstream extras."""
    expected = {_validated_relpath(r['path']).as_posix(): r for r in rows}
    extracted = set()
    with zipfile.ZipFile(archive) as bundle:
        for member in bundle.infolist():
            if member.is_dir():
                continue
            rel = _validated_relpath(member.filename).as_posix()
            if rel not in expected:
                continue
            if only_relpaths is not None and rel not in only_relpaths:
                continue
            row = expected[rel]
            path = target / rel
            if path.exists():
                if not matches(path, row):
                    raise ValueError(f'Existing asset checksum mismatch: {path}')
                extracted.add(rel)
                continue
            path.parent.mkdir(parents=True, exist_ok=True)
            temporary = path.with_name(path.name + '.part')
            with bundle.open(member) as source, temporary.open('wb') as sink:
                shutil.copyfileobj(source, sink)
            if not matches(temporary, row):
                raise ValueError(f'Upstream archive differs from locked data: {member.filename}')
            temporary.replace(path)
            extracted.add(rel)
    return extracted


def _promote_verified_files(stage_root, target_root, relpaths):
    """Move or parallel-copy already-verified files from local stage into target_root."""
    if not relpaths:
        return
    target_root.mkdir(parents=True, exist_ok=True)
    all_dirs = set()
    for rel in relpaths:
        p = (target_root / rel).parent
        while p != target_root and p.is_relative_to(target_root):
            all_dirs.add(p)
            p = p.parent
    by_depth = {}
    for d in all_dirs:
        by_depth.setdefault(len(d.parts), []).append(d)
    for depth in sorted(by_depth):
        level = by_depth[depth]
        if len(level) > 1:
            with ThreadPoolExecutor(max_workers=min(_io_workers(64), len(level))) as pool:
                list(pool.map(lambda d: d.mkdir(exist_ok=True), level))
        else:
            for d in level:
                d.mkdir(exist_ok=True)

    same_fs = False
    try:
        same_fs = os.stat(stage_root).st_dev == os.stat(target_root).st_dev
    except OSError:
        same_fs = False

    if same_fs:
        for rel in relpaths:
            os.replace(stage_root / rel, target_root / rel)
        return

    def _copy_one(rel):
        src_f = stage_root / rel
        dst_f = target_root / rel
        try:
            with src_f.open('rb') as s, dst_f.open('wb') as d:
                shutil.copyfileobj(s, d, 1024**2)
        except BaseException:
            dst_f.unlink(missing_ok=True)
            raise

    workers = min(_io_workers(64), len(relpaths))
    with ThreadPoolExecutor(max_workers=workers) as pool:
        list(pool.map(_copy_one, sorted(relpaths)))


def prepare_tree(root, lock, group):
    directory = root / 'data' / group
    rows = lock['trees'][group]
    missing = verify_tree(directory, rows)
    if not missing:
        print(f'{group}: all {len(rows)} locked files verified', flush=True)
        return
    missing_set = set(missing)
    local_tmp_base = Path(tempfile.gettempdir())
    local_tmp_base.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=local_tmp_base, prefix=f'tree-{group}-') as stage_tmp:
        stage_dir = Path(stage_tmp) / 'extracted'
        stage_dir.mkdir(parents=True, exist_ok=True)
        staged_rels = set()
        for row in lock['downloads']:
            if row['group'] != group:
                continue
            if row.get('archive'):
                if group == 'nltk':
                    relative = Path(row['path']).relative_to('tmp/prepare/downloads/nltk')
                    prefix = relative.with_suffix('').as_posix() + '/'
                    needed = any(name.startswith(prefix) for name in missing_set)
                else:
                    suffix = {'json_2.1.1_json.zip': '.json',
                              'json_2.1.1_pddl.zip': '/initial_state.pddl',
                              'json_2.1.2_tw-pddl.zip': '/game.tw-pddl'}[row['id']]
                    needed = any(name.endswith(suffix) for name in missing_set)
                if not needed:
                    continue
                # Download & SHA256-verify the zip archive itself in local temp, then extract & verify locally.
                local_zip_row = {**row, 'path': f'zips/{Path(row["path"]).name}'}
                archive_path = download_entry(Path(stage_tmp), local_zip_row)
                if group == 'nltk':
                    category = Path(row['path']).parent.name
                    cat_prefix = category + '/'
                    sub_rows = [{**r, 'path': r['path'][len(cat_prefix):]} for r in rows if r['path'].startswith(cat_prefix)]
                    sub_missing = {m[len(cat_prefix):] for m in missing_set if m.startswith(cat_prefix)}
                    got = extract_expected_zip(archive_path, stage_dir / category, sub_rows, only_relpaths=sub_missing)
                    staged_rels.update(cat_prefix + g for g in got)
                else:
                    got = extract_expected_zip(archive_path, stage_dir, rows, only_relpaths=missing_set)
                    staged_rels.update(got)
                archive_path.unlink(missing_ok=True)
            else:
                out_path = download_entry(root, row)
                if out_path.resolve().is_relative_to(directory.resolve()):
                    missing_set.discard(out_path.resolve().relative_to(directory.resolve()).as_posix())
        if staged_rels:
            print(f'Promoting {len(staged_rels)} verified {group} files into {directory}...', flush=True)
            _promote_verified_files(stage_dir, directory, staged_rels)
            missing_set.difference_update(staged_rels)
    if missing_set:
        still_missing = verify_tree(directory, [r for r in rows if r['path'] in missing_set])
        if still_missing:
            raise RuntimeError(f'{group}: source archives did not provide {len(still_missing)} files; first: {still_missing[:3]}')


def _promote_directory(src, dst):
    """Promote a staged directory into place across local POSIX or FUSE/NFS mounts."""
    src, dst = Path(src), Path(dst)
    dst.parent.mkdir(parents=True, exist_ok=True)
    try:
        src.rename(dst)
        return
    except OSError:
        pass
    dst.mkdir(parents=True, exist_ok=True)
    files = []
    for item in sorted(src.rglob('*')):
        rel = item.relative_to(src)
        out = dst / rel
        if item.is_dir():
            out.mkdir(parents=True, exist_ok=True)
        else:
            out.parent.mkdir(parents=True, exist_ok=True)
            files.append((item, out))

    def _move_file(pair):
        item, out = pair
        try:
            with item.open('rb') as s, out.open('wb') as d:
                shutil.copyfileobj(s, d, 8 * 1024**2)
            item.unlink(missing_ok=True)
        except BaseException:
            out.unlink(missing_ok=True)
            raise

    if len(files) > 1:
        with ThreadPoolExecutor(max_workers=min(8, len(files))) as pool:
            list(pool.map(_move_file, files))
    else:
        for pair in files:
            _move_file(pair)
    shutil.rmtree(src, ignore_errors=True)


def build_webshop(root):
    from bootstrap.webshop_assets import _verify
    target = root / 'data/webshop'
    if (target / 'manifest.json').exists():
        _verify(target, root)
        return
    if (target / 'indexes').exists():
        raise RuntimeError('Unverified WebShop indexes exist; inspect before rebuilding')
    os.environ['AGENTIC_OPD_WEBSHOP_DATA'] = str(target)
    sys.path.insert(0, str(CODE / 'agent_system/environments/env_package/webshop/webshop'))
    from web_agent_site.engine.engine import load_products
    products, *_ = load_products(str(target / 'items_shuffle_1000.json'), str(target / 'items_ins_v2_1000.json'))
    if len(products) != 1000:
        raise ValueError('Expected 1000 WebShop products')
    # Build Lucene index on local POSIX temp dir so FSDirectory locks/random writes work even when root is on gcsfuse/NFS.
    local_tmp_base = Path(tempfile.gettempdir())
    local_tmp_base.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=local_tmp_base, prefix='webshop-') as temp:
        stage = Path(temp)
        (stage / 'documents').mkdir()
        with (stage / 'documents/documents.jsonl').open('w') as stream:
            for product in products:
                options = ', and '.join(f'{name}: {", ".join(values)}' for name, values in product.get('options', {}).items())
                doc = {'id': product['asin'], 'contents': ' '.join([product['Title'], product['Description'], product['BulletPoints'][0], options]).lower(), 'product': product}
                stream.write(json.dumps(doc) + '\n')
        subprocess.run([sys.executable, '-m', 'pyserini.index.lucene', '--collection', 'JsonCollection',
            '--input', str(stage / 'documents'), '--index', str(stage / 'indexes'),
            '--generator', 'DefaultLuceneDocumentGenerator', '--threads', '1',
            '--storePositions', '--storeDocvectors', '--storeRaw'], check=True)
        (stage / 'indexes/write.lock').unlink(missing_ok=True)
        from pyserini.search.lucene import LuceneSearcher
        searcher = LuceneSearcher(str(stage / 'indexes'))
        if searcher.num_docs != 1000 or not searcher.search('soap'):
            raise RuntimeError('WebShop index failed its document-count/search check')
        searcher.close()
        _promote_directory(stage / 'indexes', target / 'indexes')
    files = [{'path': p.relative_to(target).as_posix(), 'bytes': p.stat().st_size, 'sha256': sha256(p)}
             for p in sorted(target.rglob('*')) if p.is_file()]
    (target / 'manifest.json').write_text(json.dumps({'benchmark': 'webshop', 'profile': 'small',
        'product_count': 1000, 'runtime_asset_root': 'data/webshop', 'files': files,
        'preparation': 'Pinned catalog + bundled WebShop conversion + pyserini Lucene index'}, indent=2) + '\n')
    _verify(target, root)


class _PrefixedBinaryStream(io.RawIOBase):
    """Prepend already-peeked header bytes onto a non-seekable binary stream."""

    def __init__(self, prefix: bytes, tail):
        self._buf = memoryview(prefix)
        self._pos = 0
        self._tail = tail

    def readable(self):
        return True

    def readinto(self, b):
        target = memoryview(b)
        rem = len(self._buf) - self._pos
        if rem > 0:
            n = min(len(target), rem)
            target[:n] = self._buf[self._pos:self._pos + n]
            self._pos += n
            return n
        chunk = self._tail.read(len(target))
        if not chunk:
            return 0
        n = len(chunk)
        target[:n] = chunk
        return n


def corpus_records(archive):
    with open_large_binary_read(archive) as raw_stream:
        head = b''
        while len(head) < 512:
            piece = raw_stream.read(512 - len(head))
            if not piece:
                break
            head += piece
        if not head:
            return
        chained = io.BufferedReader(_PrefixedBinaryStream(head, raw_stream), buffer_size=8 * 1024**2)
        is_tar = len(head) == 512 and head[257:262] == b'ustar'
        if is_tar:
            file_members = 0
            with tarfile.open(fileobj=chained, mode='r|') as bundle:
                for member in bundle:
                    if not member.isfile():
                        continue
                    file_members += 1
                    if file_members > 1 or not member.name.endswith('/wiki_dump.jsonl'):
                        raise ValueError('Unexpected Wikipedia archive structure')
                    stream = bundle.extractfile(member)
                    if stream is None:
                        raise ValueError('Unexpected Wikipedia archive structure')
                    for line in stream:
                        if line.strip():
                            row = json.loads(line)
                            yield {'id': str(row['id']), 'contents': row['contents']}
            if file_members != 1:
                raise ValueError('Unexpected Wikipedia archive structure')
        else:
            for line in chained:
                if line.strip():
                    row = json.loads(line)
                    yield {'id': str(row['id']), 'contents': row['contents']}


def _arrow_tables_equal_streaming(t1, t2, chunk_rows=65536):
    if t1.num_rows != t2.num_rows or t1.column_names != t2.column_names:
        return False
    for offset in range(0, t1.num_rows, chunk_rows):
        if not t1.slice(offset, chunk_rows).equals(t2.slice(offset, chunk_rows), check_metadata=False):
            return False
    return True


def build_corpus(root, expected_rows=21015324):
    from datasets import Dataset, Features, Value, load_from_disk
    target = root / 'data/searchR1/corpus_arrow'
    if target.exists():
        corpus = load_from_disk(str(target), keep_in_memory=False)
        if len(corpus) != expected_rows or corpus.column_names != ['id', 'contents'] or not (target / 'manifest.json').is_file():
            raise ValueError('Existing corpus has wrong count/schema or lacks its manifest')
        return
    local_tmp_base = Path(tempfile.gettempdir())
    local_tmp_base.mkdir(parents=True, exist_ok=True)
    local_free = shutil.disk_usage(local_tmp_base).free
    cache_parent = local_tmp_base if local_free >= 28 * 1024**3 else (root / 'tmp/prepare')
    stage_parent = local_tmp_base if local_free >= 42 * 1024**3 else (root / 'tmp/prepare')
    with tempfile.TemporaryDirectory(dir=cache_parent, prefix='corpus-cache-') as cache_temp, \
         tempfile.TemporaryDirectory(dir=stage_parent, prefix='corpus-stage-') as stage_temp:
        # One stream, no sorting/shuffling: FAISS document IDs require original row order.
        dataset = Dataset.from_generator(corpus_records,
            gen_kwargs={'archive': str(root / 'data/raw/searchqa/wiki-18.tar')},
            features=Features({'id': Value('string'), 'contents': Value('string')}),
            cache_dir=str(Path(cache_temp) / 'arrow'))
        if len(dataset) != expected_rows:
            raise ValueError(f'Wrong corpus count: {len(dataset)}')
        stage = Path(stage_temp) / 'corpus_arrow'
        dataset.save_to_disk(str(stage), max_shard_size='500MB')
        restored = load_from_disk(str(stage), keep_in_memory=False)
        if not _arrow_tables_equal_streaming(dataset.data.table, restored.data.table):
            raise RuntimeError('Corpus content/order changed during export')
        (stage / 'manifest.json').write_text(json.dumps({'schema_version': 1,
            'rows': len(dataset), 'columns': dataset.column_names, 'index': '../e5_Flat.index',
            'raw_archive': '../../raw/searchqa/wiki-18.tar', 'row_order': 'Original archive line order; no sorting/shuffling',
            'verification': 'Exported Arrow values compared equal to archive-derived dataset'}, indent=2) + '\n')
        _promote_directory(stage, target)


def prepare_teachers(root, lock, prefixes):
    missing = []
    for domain, spec in lock['teachers'].items():
        target = contained(root, spec['destination'])
        names = verify_tree(target, spec['files'])
        prefix = prefixes.get(domain) or spec.get('url_prefix')
        if names and not prefix:
            missing.append(domain)
            continue
        for row in spec['files']:
            if row['path'] in names:
                download_entry(root, {**row, 'id': f'teacher/{domain}/{row["path"]}',
                    'path': spec['destination'] + '/' + row['path'], 'urls': [prefix.rstrip('/') + '/' + quote(row['path'])]})
    if missing:
        raise RuntimeError('No verified network source for these trained teachers: ' + ', '.join(missing)
            + '. Copy their existing weights, or pass --teacher-source DOMAIN=HTTPS_DIRECTORY. Pretrained Qwen is not a substitute.')


def prepare(root, lock, groups, prefixes):
    for group in groups:
        print(f'Preparing {group}', flush=True)
        if group in ('alfworld', 'nltk'):
            prepare_tree(root, lock, group)
        elif group == 'teachers':
            prepare_teachers(root, lock, prefixes)
        else:
            for row in lock['downloads']:
                if row['group'] == group:
                    download_entry(root, row)
            if group == 'webshop':
                build_webshop(root)
            elif group == 'searchqa':
                build_corpus(root)
                from opd.benchmarks.agentrl_protocol import prepare_search_eval
                prepare_search_eval(root)
            elif group == 'single-turn':
                from opd.benchmarks.datasets import prepare_dataset
                for name in ('math', 'code', 'instruction_following'):
                    prepare_dataset(root, name, train=True)
                for name in ('gsm8k', 'math500', 'aime24', 'aime25', 'hmmt25', 'ifeval', 'ifbench', 'livecodebench_v5', 'livecodebench_v6'):
                    prepare_dataset(root, name)
            elif group == 'evalplus':
                from opd.benchmarks.datasets import prepare_dataset
                for name in ('humaneval_plus', 'mbpp_plus'):
                    prepare_dataset(root, name)


def configure(root):
    from opd.runtime import configure_paths
    configure_paths(root)
    # Opt in only within this process; launch scripts still default to offline.
    for name in ('AGENTIC_OPD_OFFLINE', 'HF_HUB_OFFLINE', 'HF_DATASETS_OFFLINE', 'TRANSFORMERS_OFFLINE'):
        os.environ[name] = '0'
    # configure_paths(root) already pinned JAVA_HOME and JVM_PATH; ensure java bin is on PATH.
    java_home = Path(os.environ.get('JAVA_HOME') or sys.prefix)
    os.environ['JAVA_HOME'] = str(java_home)
    os.environ['PATH'] = str(java_home / 'bin') + os.pathsep + os.environ['PATH']
    (root / 'tmp/prepare').mkdir(parents=True, exist_ok=True)


def check_urls(root, lock, groups, prefixes):
    import requests
    rows = [r for r in lock['downloads'] if r['group'] in groups]
    def check(row):
        results = []
        for url in row['urls']:
            for attempt in range(3):
                try:
                    with requests.get(url, headers={'Range': 'bytes=0-0'}, stream=True, timeout=(20, 30)) as response:
                        response.raise_for_status()
                        content_type = response.headers.get('Content-Type', '')
                        if 'text/html' in content_type:
                            raise ValueError('HTML page instead of asset')
                        next(response.iter_content(1))
                        results.append({'url': url, 'ok': True, 'status': response.status_code})
                        break
                except Exception as error:
                    if attempt == 2:
                        results.append({'url': url, 'ok': False, 'error_type': type(error).__name__})
            if results[-1]['ok']:
                break
        return {'id': row['id'], 'ok': any(r['ok'] for r in results), 'sources': results}
    report = list(ThreadPoolExecutor(max_workers=3).map(check, rows))
    if 'teachers' in groups:
        for domain, spec in lock['teachers'].items():
            prefix = prefixes.get(domain) or spec.get('url_prefix')
            if not prefix:
                report.append({'id': 'teacher/' + domain, 'ok': False,
                               'sources': [], 'error': 'No verified public source URL'})
            else:
                for row in spec['files']:
                    report.append(check({'id': f'teacher/{domain}/{row["path"]}',
                                         'urls': [prefix.rstrip('/') + '/' + quote(row['path'])]}))
    out = root / 'logs/prepare/url_check.json'
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({'note': 'Reachability only, not a full download/hash verification.', 'results': report}, indent=2) + '\n')
    for item in report:
        if not item['ok']:
            print('UNAVAILABLE: ' + item['id'], flush=True)
    print(f'URL check: {sum(x["ok"] for x in report)}/{len(report)} reachable; report: {out}')
    return all(x['ok'] for x in report)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--project-root', type=Path, default=CODE.parent)
    parser.add_argument('--groups', default='all', help='Comma-separated all/data/models or ' + ','.join(GROUPS))
    parser.add_argument('--plan', action='store_true', help='List sources and destinations without writing/downloading')
    parser.add_argument('--check-urls', action='store_true', help='Probe network sources; does not prove complete downloads')
    parser.add_argument('--verify', action='store_true', help='Verify existing data/models inventories without network')
    parser.add_argument('--finalize', action='store_true', help='Write portable manifests after successful preparation')
    parser.add_argument('--teacher-source', action='append', default=[], metavar='DOMAIN=HTTPS_DIRECTORY')
    args = parser.parse_args()
    root = args.project_root.resolve()
    lock = json.loads((CODE / 'scripts/asset_sources.lock.json').read_text())
    groups = []
    for value in args.groups.split(','):
        names = GROUPS if value == 'all' else DATA_GROUPS if value == 'data' else ('pretrained', 'teachers') if value == 'models' else (value,)
        for name in names:
            if name not in GROUPS:
                parser.error(f'Unknown group {name}')
            if name not in groups:
                groups.append(name)
    prefixes = {}
    for value in args.teacher_source:
        key, separator, url = value.partition('=')
        if not separator or key not in lock['teachers'] or urlparse(url).scheme != 'https':
            parser.error('--teacher-source must be DOMAIN=https://... with a known domain')
        prefixes[key] = url
    if args.plan:
        for row in lock['downloads']:
            if row['group'] in groups:
                print(f'{row["group"]}: {row["urls"][0]} -> {row["path"]}')
        if 'teachers' in groups:
            for domain, spec in lock['teachers'].items():
                print(f'teacher/{domain}: {prefixes.get(domain) or spec["url_prefix"] or "PUBLIC SOURCE NOT CONFIRMED"} -> {spec["destination"]}')
        print('Build: ALFWorld/NLTK extraction; WebShop Lucene; Wikipedia Arrow; normalized Parquet; fixed SearchQA evaluation subset.')
        return
    if args.verify:
        for directory in ('data', 'models'):
            print(json.dumps(verify_manifest(root / directory)))
        return
    if args.check_urls:
        if not check_urls(root, lock, groups, prefixes):
            raise SystemExit(1)
        return
    manifest_targets = []
    if any(g in DATA_GROUPS for g in groups):
        manifest_targets.append('data')
    if any(g in ('pretrained', 'teachers') for g in groups):
        manifest_targets.append('models')
    configure(root)
    with (root / 'tmp/prepare.lock').open('w') as guard:
        fcntl.flock(guard, fcntl.LOCK_EX | fcntl.LOCK_NB)
        # Check pre-existing inventories before any explicit manifest update.
        if args.finalize:
            for name in manifest_targets:
                if (root / name / 'manifest.json').exists():
                    verify_manifest(root / name)
        prepare(root, lock, groups, prefixes)
        if args.finalize:
            for name in manifest_targets:
                if (root / name).is_dir() and any((root / name).iterdir()):
                    print(json.dumps(write_manifest(root / name)))
        print('Selected assets prepared successfully.')


if __name__ == '__main__':
    main()
