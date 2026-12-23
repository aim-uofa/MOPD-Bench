"""Open-source readiness tests: mixed-seed evaluation schedule, batched retriever, JVM resolution, and one-click scripts."""

import asyncio
import os
from pathlib import Path
import subprocess
import tempfile
import threading
from types import SimpleNamespace

import pytest


def test_resolve_eval_seed_schedule():
    from opd.benchmarks.eval_runner import resolve_eval_seed_schedule

    benches = ["gsm8k", "aime24", "hmmt25", "searchqa", "webshop"]

    args_std = SimpleNamespace(num_seeds=4, comp_math_seeds=32, seeds=None)
    base, bmap = resolve_eval_seed_schedule(args_std, benches)
    assert base == [0, 1, 2, 3]
    assert args_std.num_seeds == 4
    assert args_std.comp_math_seeds == 32
    assert bmap["gsm8k"] == [0, 1, 2, 3]
    assert bmap["searchqa"] == [0, 1, 2, 3]
    assert bmap["webshop"] == [0, 1, 2, 3]
    assert bmap["aime24"] == list(range(32))
    assert bmap["hmmt25"] == list(range(32))

    args_single = SimpleNamespace(num_seeds=1, comp_math_seeds=None, seeds=None)
    _, bmap_single = resolve_eval_seed_schedule(args_single, benches)
    assert bmap_single["gsm8k"] == [0]
    assert bmap_single["aime24"] == [0]

    args_explicit = SimpleNamespace(num_seeds=4, comp_math_seeds=32, seeds=[2, 7])
    _, bmap_exp = resolve_eval_seed_schedule(args_explicit, benches)
    assert bmap_exp["gsm8k"] == [2, 7]
    assert bmap_exp["aime24"] == [2, 7]


def test_dynamic_microbatch_retriever_coalesces_and_caches(monkeypatch):
    httpx = pytest.importorskip("httpx")
    from examples.search.retriever import retrieval_server as server

    batch_calls = []
    monkeypatch.setenv("AGENTIC_OPD_RETRIEVER_THREADS", "2")
    monkeypatch.setenv("MOPD_RETRIEVER_MAX_BATCH", "64")
    monkeypatch.setenv("MOPD_RETRIEVER_BATCH_WINDOW_MS", "20")
    monkeypatch.setenv("MOPD_RETRIEVER_CACHE_SIZE", "1024")
    monkeypatch.setattr(server.faiss, "omp_set_num_threads", lambda n: None)

    class BatchRetriever:
        def __init__(self, config):
            self.thread_id = threading.get_ident()

        def search(self, query, num, return_score):
            docs = [{"contents": f"{query}:{num}"}]
            return (docs, [0.75]) if return_score else docs

        def batch_search(self, query_list, num, return_score):
            assert threading.get_ident() == self.thread_id
            batch_calls.append((list(query_list), num))
            docs_l = [[{"contents": f"{q}:{num}"}] for q in query_list]
            scores_l = [[0.75] for _ in query_list]
            return (docs_l, scores_l) if return_score else docs_l

    async def run_client():
        app = server.create_app(server.Config(faiss_gpu=False, retrieval_topk=3), BatchRetriever)
        async with app.router.lifespan_context(app):
            async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as client:
                resps = await asyncio.gather(*[
                    client.post("/retrieve", json={"query": f"q_{i % 8}", "return_scores": True})
                    for i in range(24)
                ])
                for i, r in enumerate(resps):
                    assert r.status_code == 200
                    assert r.json() == {
                        "result": [[{"document": {"contents": f"q_{i % 8}:3"}, "score": 0.75}]],
                        "faiss_device": "cpu",
                    }
                prev_calls = len(batch_calls)
                r_cached = await client.post("/retrieve", json={"query": "q_3", "return_scores": False})
                assert r_cached.status_code == 200
                assert r_cached.json() == {"result": [[{"contents": "q_3:3"}]], "faiss_device": "cpu"}
                assert len(batch_calls) == prev_calls

    asyncio.run(run_client())
    total_unique_searched = sum(len(qs) for qs, _ in batch_calls)
    assert total_unique_searched == 8
    assert len(batch_calls) < 8


def test_explicit_and_symlinked_jvm_resolution(monkeypatch, tmp_path):
    from opd import runtime

    real_jdk = tmp_path / "sys_jdk11"
    real_jvm = real_jdk / "lib/server/libjvm.so"
    real_jvm.parent.mkdir(parents=True)
    real_jvm.write_bytes(b"jvm")

    venv = tmp_path / "venv"
    link_jvm = venv / "lib/server/libjvm.so"
    link_jvm.parent.mkdir(parents=True)
    link_jvm.symlink_to(real_jvm)

    monkeypatch.setattr(os, "environ", dict(os.environ))
    monkeypatch.setattr(tempfile, "tempdir", tempfile.tempdir)
    monkeypatch.setenv("AGENTIC_OPD_ENV", str(venv))
    runtime.configure_paths(tmp_path)
    assert os.environ["JVM_PATH"] == str(real_jvm.resolve())
    assert os.environ["JAVA_HOME"] == str(real_jdk.resolve())


def test_conda_forge_lib_jvm_layout_resolution(monkeypatch, tmp_path):
    import sys
    from opd import runtime

    conda_env = tmp_path / "conda-envs/mopd_eval"
    jdk_home = conda_env / "lib/jvm"
    real_jvm = jdk_home / "lib/server/libjvm.so"
    real_jvm.parent.mkdir(parents=True)
    real_jvm.write_bytes(b"jvm")

    monkeypatch.setattr(sys, "prefix", str(tmp_path / "sys_python"))
    monkeypatch.setattr(os, "environ", dict(os.environ))
    monkeypatch.setattr(tempfile, "tempdir", tempfile.tempdir)
    monkeypatch.delenv("AGENTIC_OPD_ENV", raising=False)
    monkeypatch.delenv("OPD_JVM_PATH", raising=False)
    runtime.configure_paths(tmp_path)
    assert os.environ["JVM_PATH"] == str(real_jvm.resolve())
    assert os.environ["JAVA_HOME"] == str(jdk_home.resolve())
    assert os.environ["AGENTIC_OPD_ENV"] == str(conda_env.resolve())

    bootstrap = runtime.CODE_ROOT / "bootstrap/paths.sh"
    env_in = {k: v for k, v in os.environ.items() if k not in ("AGENTIC_OPD_ROOT", "AGENTIC_OPD_ENV", "JAVA_HOME", "JVM_PATH")}
    env_in["AGENTIC_OPD_ROOT"] = str(tmp_path)
    result = subprocess.run(
        ["bash", "-c", 'source "$1"; printf "%s\n%s" "$JAVA_HOME" "$JVM_PATH"', "--", str(bootstrap)],
        check=True, capture_output=True, text=True, env=env_in,
    )
    assert result.stdout.splitlines() == [str(jdk_home), str(real_jvm)]


@pytest.mark.parametrize(
    "script_name",
    [
        "setup_env_gpu.sh",
        "setup_env_tpu.sh",
        "download_models.sh",
        "train_gpu.sh",
        "train_tpu.sh",
        "eval_gpu.sh",
        "eval_tpu.sh",
    ],
)
def test_one_click_scripts_help(script_name):
    code_root = Path(__file__).resolve().parents[2]
    script = code_root / "scripts" / script_name
    assert script.is_file() and os.access(script, os.X_OK)
    res = subprocess.run(["bash", str(script), "--help"], capture_output=True, text=True, timeout=15)
    assert res.returncode == 0, f"{script_name} --help failed: {res.stderr}"
    assert "Usage:" in res.stdout


def test_eval_launchers_resolve_pretrained_teacher_and_checkpoint_targets(tmp_path):
    code_root = Path(__file__).resolve().parents[2]
    fake_scripts = tmp_path / "repo" / "scripts"
    fake_scripts.mkdir(parents=True)
    calls_log = tmp_path / "calls.log"

    # Copy eval_gpu.sh into a temporary repo alongside a stub mopd.sh that records argv
    eval_gpu_copy = fake_scripts / "eval_gpu.sh"
    eval_gpu_copy.write_text((code_root / "scripts" / "eval_gpu.sh").read_text())
    eval_gpu_copy.chmod(0o755)
    stub_mopd = fake_scripts / "mopd.sh"
    stub_mopd.write_text(
        "#!/usr/bin/env bash\n"
        f'printf "%s\\n" "$*" >> "{calls_log}"\n'
    )
    stub_mopd.chmod(0o755)

    ws = tmp_path / "workspace"
    (ws / "models" / "pretrained_models" / "Qwen3.5-2B").mkdir(parents=True)
    for suf in ("math", "code", "instruction_following", "ALFWorld", "WebShop", "SearchQA"):
        (ws / "models" / "teacher_models" / f"Qwen3.5-2B-GRPO-{suf}").mkdir(parents=True)
    rel_ckpt = ws / "checkpoints" / "demo_run" / "global_step_300"
    rel_ckpt.mkdir(parents=True)

    # 1) Reject missing or conflicting model selectors
    r_none = subprocess.run(["bash", str(eval_gpu_copy), "--project-root", str(ws)], capture_output=True, text=True)
    assert r_none.returncode == 2
    r_both = subprocess.run(
        ["bash", str(eval_gpu_copy), "--pretrained", "--teacher", "math", "--project-root", str(ws)],
        capture_output=True,
        text=True,
    )
    assert r_both.returncode == 2

    # 2) --pretrained --size 2b
    r_pre = subprocess.run(
        ["bash", str(eval_gpu_copy), "--pretrained", "--size", "2b", "--benchmarks", "gsm8k,aime24", "--project-root", str(ws)],
        capture_output=True,
        text=True,
        check=True,
    )
    assert r_pre.returncode == 0

    # 3) --teacher all --size 2b expands to all 6 domain teachers
    r_tall = subprocess.run(
        ["bash", str(eval_gpu_copy), "--teacher", "all", "--size", "2b", "--run-name", "eval_t2b", "--project-root", str(ws)],
        capture_output=True,
        text=True,
        check=True,
    )
    assert r_tall.returncode == 0

    # 4) --checkpoint with relative path normalizes to absolute path
    r_ckpt = subprocess.run(
        ["bash", str(eval_gpu_copy), "--checkpoint", "checkpoints/demo_run/global_step_300", "--project-root", str(ws)],
        cwd=str(ws),
        capture_output=True,
        text=True,
        check=True,
    )
    assert r_ckpt.returncode == 0

    lines = calls_log.read_text().strip().splitlines()
    assert len(lines) == 1 + 6 + 1
    assert f"--model {ws.resolve()}/models/pretrained_models/Qwen3.5-2B" in lines[0]
    assert "--num-seeds 4 --comp-math-seeds 32" in lines[0]
    for idx, suf in enumerate(("math", "code", "instruction_following", "ALFWorld", "WebShop", "SearchQA"), start=1):
        assert f"--model {ws.resolve()}/models/teacher_models/Qwen3.5-2B-GRPO-{suf}" in lines[idx]
    assert f"--model {rel_ckpt.resolve()}" in lines[7]
