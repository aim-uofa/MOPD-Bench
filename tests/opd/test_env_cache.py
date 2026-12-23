"""Pool lifetime, reset isolation and concurrent input preparation without GPUs."""

from concurrent.futures import ThreadPoolExecutor
import os
from pathlib import Path
import subprocess
import sys

from omegaconf import OmegaConf
import pytest

from opd.benchmarks.config import build_benchmark_config
from opd.benchmarks.env_cache import EvaluationEnvCache, environment_key, evaluation_pool_cpus


def config(root, name="alfworld", count=2):
    return OmegaConf.create(build_benchmark_config(name, root, "standard", seed=0, val_batch_size=count))


class Pool:
    def __init__(self):
        self.envs = self
        self.closed = False
        self.alive = True

    def ready(self, timeout=None):
        if not self.alive:
            raise RuntimeError("actor died")

    def close(self):
        self.closed = True


def test_private_caches_reuse_only_matching_configuration_and_close_own_pools(tmp_path):
    first, second = EvaluationEnvCache(), EvaluationEnvCache()
    cfg = config(tmp_path)
    with first.acquire("alfworld", cfg, Pool) as (a, hit):
        assert not hit
    with first.acquire("alfworld", config(tmp_path), Pool) as (again, hit):
        assert hit and again is a
    with first.acquire("alfworld", config(tmp_path, count=1), Pool) as (subset, hit):
        assert not hit and subset is not a
    with second.acquire("alfworld", cfg, Pool) as (b, hit):
        assert not hit and b is not a
    first.close()
    assert a.closed and subset.closed and not b.closed
    with second.acquire("alfworld", cfg, Pool) as (again, hit):
        assert again is b and hit
    second.close()
    assert b.closed


def test_failed_or_dead_pool_is_discarded_and_rebuilt(tmp_path):
    cfg = config(tmp_path)
    with EvaluationEnvCache() as cache:
        with pytest.raises(ValueError, match="episode failed"):
            with cache.acquire("alfworld", cfg, Pool) as (bad, _):
                raise ValueError("episode failed")
        assert bad.closed
        with cache.acquire("alfworld", cfg, Pool) as (dead, hit):
            assert not hit
        dead.alive = False
        with cache.acquire("alfworld", cfg, Pool) as (replacement, hit):
            assert dead.closed and not hit and replacement is not dead


def test_cache_rejects_concurrent_use_and_forked_owner(tmp_path, monkeypatch):
    cache, cfg = EvaluationEnvCache(), config(tmp_path)
    with cache.acquire("alfworld", cfg, Pool):
        with pytest.raises(RuntimeError, match="concurrently"):
            with cache.acquire("alfworld", cfg, Pool):
                pass
    with monkeypatch.context() as patch:
        patch.setattr(os, "getpid", lambda: cache.owner_pid + 1)
        with pytest.raises(RuntimeError, match="another process"):
            cache.close()
    cache.close()


def test_cache_keys_include_seed_assets_and_configuration(tmp_path):
    cfg = config(tmp_path)
    baseline = environment_key("alfworld", cfg)
    cfg.env.alfworld.fixed_eval_seed += 1
    assert environment_key("alfworld", cfg) != baseline
    cfg = config(tmp_path)
    (tmp_path / "data").mkdir()
    (tmp_path / "data/manifest.json").write_text('{"version": 2}')
    assert environment_key("alfworld", cfg) != baseline


def test_cpu_budget_sums_both_resident_pools_and_deduplicates_repeated_models(tmp_path):
    alf, web = config(tmp_path, count=140), config(tmp_path, "webshop", 128)
    assert evaluation_pool_cpus([("alfworld", alf), ("webshop", web), ("alfworld", alf)]) == 27
    assert evaluation_pool_cpus([("alfworld", config(tmp_path, count=16)), ("alfworld", alf)]) == 16


@pytest.mark.parametrize("name", ["alfworld", "webshop"])
def test_eval_factory_only_builds_validation_and_cleans_failed_readiness(tmp_path, monkeypatch, name):
    from agent_system.environments import env_manager
    import importlib

    package = importlib.import_module(f"agent_system.environments.env_package.{name}")
    created = []
    cfg = config(tmp_path, name)

    def build(*args, **kwargs):
        assert kwargs["is_train"] is False
        assert args[2 if name == "alfworld" else 1] == 2
        obj = Pool()
        created.append(obj)
        return obj

    monkeypatch.setattr(package, f"build_{name}_envs", build)
    env = env_manager.make_eval_env(cfg)
    assert env.envs is created[0] and len(created) == 1
    env.close()
    assert created[0].closed
    monkeypatch.setattr(Pool, "ready", lambda *a, **kw: (_ for _ in ()).throw(RuntimeError("initialization failed")))
    with pytest.raises(RuntimeError, match="initialization failed"):
        env_manager.make_eval_env(cfg)
    assert created[-1].closed


@pytest.mark.parametrize("name", ["alfworld", "webshop"])
def test_reuse_valid_placeholders_and_repair_damaged_files(tmp_path, monkeypatch, name):
    import pyarrow as pa
    import pyarrow.parquet as pq
    from opd.benchmarks.assets import prepare_benchmark_data

    def prepare():
        return prepare_benchmark_data(name, tmp_path, "standard", train_batch_size=1, val_batch_size=2)["data"]

    data = prepare()
    with monkeypatch.context() as patch:
        patch.setattr(pq, "write_table", lambda *args: pytest.fail("Valid placeholder was rewritten"))
        prepare()
    Path(data["train_files"]).write_bytes(b"truncated")
    pq.write_table(pa.table({"wrong_size": [1]}), data["val_files"])
    prepare()
    assert [pq.read_metadata(data[key]).num_rows for key in ("train_files", "val_files")] == [1, 2]


def test_concurrent_preparation_uses_unique_temp_files(tmp_path, monkeypatch):
    import threading
    import pyarrow.parquet as pq
    from opd.benchmarks.assets import prepare_benchmark_data

    original = pq.write_table
    barrier, paths = threading.Barrier(2), []

    def write(table, path):
        paths.append(str(path))
        barrier.wait(timeout=10)
        original(table, path)

    monkeypatch.setattr(pq, "write_table", write)
    with ThreadPoolExecutor(max_workers=2) as executor:
        futures = [executor.submit(prepare_benchmark_data, "alfworld", tmp_path, "standard",
                                   seed=0, train_batch_size=1, val_batch_size=2) for _ in range(2)]
        configs = [future.result(timeout=20) for future in futures]
    assert len(set(paths)) == 4
    assert len(pq.read_table(configs[0]["data"]["val_files"])) == 2
    assert not list(tmp_path.rglob("*.tmp"))


def test_ray_job_directories_are_short_stable_and_process_private(monkeypatch):
    from opd.runtime import ray_job_temp_dir

    monkeypatch.delenv("OPD_RAY_TMPDIR", raising=False)
    first = ray_job_temp_dir()
    assert ray_job_temp_dir() == first
    script = "from opd.runtime import ray_job_temp_dir; print(ray_job_temp_dir())"
    second = subprocess.check_output([sys.executable, "-B", "-c", script], text=True).strip()
    assert second != first
    suffix = "/session_2026-11-19_12-00-00_123456_1234567/sockets/plasma_store"
    assert len(os.fsencode(first + suffix)) <= 107
