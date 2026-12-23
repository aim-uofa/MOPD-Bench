"""Shared environment lifetime, isolated model outputs and teardown boundaries."""

import json
import os
from pathlib import Path
from types import SimpleNamespace

import pytest

from opd.benchmarks import eval_batch, eval_runner
from opd.benchmarks.env_cache import EvaluationEnvCache
from opd.mopd import parser


def batch_args(root, names=("first", "second")):
    model = root / "model"
    model.mkdir(exist_ok=True)
    (model / "config.json").write_text('{}')
    argv = ["eval-batch", "--project-root", str(root), "--run-name", "batch", "--gpus", "1"]
    for name in names:
        argv += ["--job", str(model), "alfworld,webshop", name]
    return parser().parse_args(argv)


@pytest.mark.parametrize("fail", [False, True])
def test_batch_retains_environments_but_closes_each_model_and_logs_separately(tmp_path, monkeypatch, fail):
    args = batch_args(tmp_path)
    events, pools = [], []
    monkeypatch.setattr(eval_batch, "configure_paths", lambda root: Path(root))
    monkeypatch.setattr(eval_runner, "configure_paths", lambda root: Path(root))

    class Pool:
        def __init__(self):
            self.envs = self
            self.closed = False
            pools.append(self)

        def ready(self, **kw):
            assert not self.closed

        def close(self):
            self.closed = True

    class Job:
        def __init__(self, *a, **kw):
            self.env_cache = EvaluationEnvCache()

        def start(self):
            events.append("start")

        def close(self):
            self.env_cache.close()
            events.append("shutdown")

    class Backend:
        def __init__(self, model, selected):
            assert selected.force_ray_backend
            self.name = selected.run_name
            events.append("load_" + self.name)

        def close(self):
            assert not any(p.closed for p in pools)
            events.append("unload_" + self.name)

    def evaluate(backend, selected, output, names, seeds, *, env_cache):
        os.write(1, ("model-output-" + backend.name + "\n").encode())
        for name in names:
            with env_cache.acquire(name, eval_runner.agent_config(name, selected), Pool) as (pool, hit):
                assert hit == (backend.name == "second")
                assert not pool.closed
        if fail and backend.name == "second":
            raise RuntimeError("evaluation interrupted")

    monkeypatch.setattr(eval_runner, "EvaluationJob", Job)
    monkeypatch.setattr(eval_runner, "InferenceBackend", Backend)
    monkeypatch.setattr(eval_runner, "evaluate_suite", evaluate)
    if fail:
        with pytest.raises(RuntimeError, match="evaluation interrupted"):
            eval_batch.run_batch(args)
    else:
        eval_batch.run_batch(args)
    assert len(pools) == 2 and all(p.closed for p in pools)
    assert events == ["start", "load_first", "unload_first", "load_second", "unload_second", "shutdown"]
    status = json.loads((tmp_path / "results_eval/batch/status.json").read_text())
    assert [r['status'] for r in status['runs']] == ["completed", "failed" if fail else "completed"]
    for name in ("first", "second"):
        content = (tmp_path / "logs/eval" / name / "console.log").read_text()
        assert f"model-output-{name}" in content
        other = "second" if name == "first" else "first"
        assert f"model-output-{other}" not in content
        state = json.loads((tmp_path / "results_eval" / name / "status.json").read_text())
        assert state['status'] == ("failed" if fail and name == "second" else "completed")


@pytest.mark.parametrize("names", [("same", "same"), ("parent", "parent/child"), ("batch", "other")])
def test_batch_rejects_overlapping_outputs_before_starting(tmp_path, monkeypatch, names):
    args = batch_args(tmp_path, names)
    monkeypatch.setattr(eval_batch, "configure_paths", lambda root: root)
    with pytest.raises(ValueError, match="distinct|overlap"):
        eval_batch.run_batch(args)
    assert not (tmp_path / "results_eval").exists()


def test_batch_models_have_distinct_shared_barriers(tmp_path):
    args = batch_args(tmp_path)
    args.sync_dir = str(tmp_path / "sync")
    jobs = eval_batch.resolve_jobs(args)
    assert [Path(job.sync_dir) for job, _ in jobs] == [tmp_path / "sync" / f"job_{i}" for i in range(2)]


def test_batch_rejects_completed_result_before_loading_any_model(tmp_path):
    args = batch_args(tmp_path)
    (tmp_path / "results_eval/second").mkdir(parents=True)
    with pytest.raises(FileExistsError):
        eval_batch.resolve_jobs(args)
    assert not (tmp_path / "results_eval/first").exists()


def test_job_budgets_all_resident_pools_and_owns_its_ray_session(tmp_path, monkeypatch):
    import ray

    args = batch_args(tmp_path)
    args.gpus = 8
    jobs = eval_batch.resolve_jobs(args)
    calls = []
    monkeypatch.setattr(ray, "is_initialized", lambda: False)
    monkeypatch.setattr(ray, "init", lambda **kw: calls.append(kw))
    monkeypatch.setattr(ray, "shutdown", lambda: calls.append("shutdown"))
    job = eval_runner.EvaluationJob(args, [(a, a.benchmarks) for a, _ in jobs], batch=True)
    job.start()
    assert calls[0]['num_cpus'] >= 27 + 8
    assert calls[0]['num_gpus'] == 8 and calls[0]['address'] == 'local'
    job.close()
    assert calls[-1] == 'shutdown'
    monkeypatch.setattr(ray, "is_initialized", lambda: True)
    foreign = eval_runner.EvaluationJob(args, [(a, a.benchmarks) for a, _ in jobs], batch=True)
    with pytest.raises(RuntimeError, match="own Ray"):
        foreign.start()
    foreign.close()
    assert calls.count('shutdown') == 1


def test_one_gpu_batch_uses_disposable_replica_without_recursive_pool(monkeypatch, tmp_path):
    import verl.utils
    from opd.benchmarks import inference_dp

    args = eval_batch.resolve_jobs(batch_args(tmp_path))[0][0]
    calls = []
    monkeypatch.setattr(verl.utils, 'hf_tokenizer', lambda *a: object())
    monkeypatch.setattr(inference_dp, 'QuestionParallelPool', lambda *a: calls.append('pool') or object())
    backend = eval_runner.InferenceBackend('/model', args)
    assert backend.pool and calls == ['pool']
    monkeypatch.setattr(eval_runner, 'InferenceBackend', lambda model, selected: calls.append(selected))
    inference_dp.InferenceReplica('/model', args, 0)
    assert calls[-1].gpus == 1 and not calls[-1].force_ray_backend


def test_validation_passes_same_cache_across_steps(tmp_path, monkeypatch):
    from opd.training import validation

    args = eval_batch.resolve_jobs(batch_args(tmp_path))[0][0]
    cache, seen = EvaluationEnvCache(), []

    def evaluate(backend, args, output, names, seeds, *, env_cache):
        seen.append(env_cache)
        return {}

    monkeypatch.setattr(validation, 'evaluate_suite', evaluate)
    for step in (10, 20):
        validation.run_validation(SimpleNamespace(world_size=1), None, args, step, tmp_path, env_cache=cache)
    assert seen == [cache, cache]
    cache.close()
