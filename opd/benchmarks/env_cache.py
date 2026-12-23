"""Process-owned evaluation pools; never shared between independent Ray jobs."""

from contextlib import contextmanager
import json
import math
import os
from pathlib import Path
import warnings

from omegaconf import OmegaConf

CACHED_BENCHMARKS = frozenset({"alfworld", "webshop"})
FULL_SIZES = {"alfworld": 140, "webshop": 128, "searchqa": 3125}


def environment_key(benchmark, config):
    """Include pool shape, task/catalog seeds, protocol and the asset revision.

    Assets are immutable during a job. Re-preparing data must update its
    manifest; its filesystem identity prevents reuse after replacing a release.
    Models and sampling seeds do not participate in environment selection.
    """
    data_root = Path(config.env[benchmark].data_root).resolve()
    revisions = []
    for path in (data_root, data_root.parent / "manifest.json"):
        stat = path.stat() if path.exists() else None
        revisions.append((str(path), (stat.st_ino, stat.st_size, stat.st_mtime_ns) if stat else None))
    return json.dumps({"benchmark": benchmark, "config": OmegaConf.to_container(config, resolve=True),
                       "assets": revisions}, sort_keys=True)


def evaluation_pool_cpus(configs):
    """Reserve all distinct resident pools, including different subset sizes."""
    pools = {}
    for benchmark, config in configs:
        if benchmark in CACHED_BENCHMARKS:
            pools[environment_key(benchmark, config)] = (
                config.data.val_batch_size * float(config.env.resources_per_worker.num_cpus)
            )
    return math.ceil(sum(pools.values()))


class EvaluationEnvCache:
    def __init__(self):
        self.owner_pid = os.getpid()
        self._entries = {}
        self._busy = set()
        self._closed = False

    def _check_owner(self):
        if os.getpid() != self.owner_pid or self._closed:
            raise RuntimeError("Evaluation environment cache belongs to another process or is closed")

    def _discard(self, key):
        env = self._entries.pop(key, None)
        if env is not None:
            try:
                env.close()
            except Exception as error:
                warnings.warn(f"Evaluation environment cleanup failed: {error}", RuntimeWarning)

    @contextmanager
    def acquire(self, benchmark, config, factory):
        self._check_owner()
        key = environment_key(benchmark, config)
        if key in self._busy:
            raise RuntimeError("Cannot use the same evaluation pool concurrently")
        hit = key in self._entries
        if hit:
            try:
                self._entries[key].envs.ready(timeout=30)
            except Exception:
                self._discard(key)
                hit = False
        if not hit:
            # The factory owns cleanup if construction fails partway through.
            self._entries[key] = factory()
        self._busy.add(key)
        try:
            yield self._entries[key], hit
        except BaseException:
            # Never retain an uncertain episode or a dead actor after failure.
            self._discard(key)
            raise
        finally:
            self._busy.discard(key)

    def close(self):
        if self._closed:
            return
        self._check_owner()
        for key in list(self._entries):
            self._discard(key)
        self._closed = True

    def __enter__(self):
        self._check_owner()
        return self

    def __exit__(self, *exc):
        self.close()
