#!/usr/bin/env python3
"""Inspect/delete known rebuildable caches, refusing active users. See prepare_assets.md."""
import argparse
import json
import os
from pathlib import Path
import shutil

REBUILDABLE = {
    'pycache', 'numba', 'tvm-ffi', 'conda', 'conda-pkgs', 'torch-extensions',
    'torch_extensions', 'flashinfer-workspace', 'flashinfer-cubins', 'downloads',
    'tilelang', 'benchmark_inputs', 'cuda', 'inductor', 'torchinductor', 'vllm',
    'pip', 'huggingface', 'triton', 'matplotlib', 'torch', 'cutlass', 'tvm-test-data',
    'java-prefs',
}


def active_users(cache):
    result = []
    prefix = str(cache) + '/'
    for process in Path('/proc').iterdir():
        if not process.name.isdigit() or int(process.name) == os.getpid():
            continue
        try:
            if process.stat().st_uid != os.getuid():
                continue
            names = [process / 'cwd', *(process / 'fd').iterdir()]
            used = any(os.readlink(name).startswith(prefix) for name in names if name.is_symlink())
            if not used:
                used = prefix in (process / 'maps').read_text()
            if used:
                result.append(int(process.name))
        except (FileNotFoundError, PermissionError, ProcessLookupError):
            continue
    return result


def clean(root, apply=False):
    cache = root / 'cache'
    if cache.is_symlink() or not cache.resolve().is_relative_to(root.resolve()):
        raise ValueError('Refusing a cache symlink/outside path')
    if not cache.is_dir():
        return {'bytes_removed': 0, 'removed': [], 'preserved': [], 'active_pids': []}
    active = active_users(cache)
    if active:
        raise RuntimeError(f'Cache is in use by PIDs {active}; stop those jobs before cleaning')
    removed, preserved, total = [], [], 0
    for path in sorted(cache.iterdir()):
        if path.is_symlink():
            preserved.append(path.name)
            continue
        empty = path.is_dir() and not any(p.is_file() or p.is_symlink() for p in path.rglob('*'))
        disposable = path.name in REBUILDABLE or path.name == 'pytest' or path.name.startswith('pytest-')
        if not (empty or disposable):
            # Configuration/authentication and any unknown content need review.
            preserved.append(path.name)
            continue
        size = sum(p.stat().st_size for p in path.rglob('*') if p.is_file() and not p.is_symlink()) if path.is_dir() else path.stat().st_size
        removed.append({'path': path.name, 'bytes': size})
        total += size
        if apply:
            if path.is_dir():
                shutil.rmtree(path)
            else:
                path.unlink()
    return {'applied': apply, 'bytes_removed' if apply else 'bytes_reclaimable': total,
            'removed' if apply else 'candidates': removed, 'preserved': preserved, 'active_pids': active}


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--project-root', type=Path, default=Path(__file__).resolve().parents[2])
    parser.add_argument('--apply', action='store_true', help='Delete inspected known caches; default only reports')
    args = parser.parse_args()
    root = args.project_root.resolve()
    report = clean(root, args.apply)
    if args.apply:
        out = root / 'logs/prepare/cache_cleanup.json'
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps(report, indent=2))
