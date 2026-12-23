import json
from collections import Counter

import numpy as np
import pytest

from opd.benchmarks.agentrl_protocol import SEARCH_EVAL_COUNTS, search_eval_indices, alfworld_category
from opd.benchmarks.catalog import expand_benchmarks
from opd.benchmarks.datasets import normalize
from opd.benchmarks.eval_runner import paper_columns
from opd.training.mopd_runner import make_config
from opd.training.schedule import DomainRoute
from opd.mopd import parser
from opd.method_names import LEGACY_METHOD_NAMES


def test_fixed_search_subset_restarts_rng_for_each_source():
    sources = [name for name, count in SEARCH_EVAL_COUNTS.items() for _ in range(count + (13 if count == 500 else 0))]
    selected = search_eval_indices(sources)
    assert Counter(np.array(sources)[selected]) == SEARCH_EVAL_COUNTS
    expected = []
    for name in SEARCH_EVAL_COUNTS:
        pool = [i for i, source in enumerate(sources) if source == name]
        if len(pool) > 500:
            chosen = np.random.RandomState(0).choice(len(pool), 500, replace=False)
            pool = [pool[i] for i in chosen]
        expected.extend(pool)
    assert selected.tolist() == sorted(expected)


def test_training_duplicate_source_ids_preserve_both_rows():
    original = {"id": "duplicate", "context_messages": [{"role": "user", "content": "write code"}]}
    first = normalize("code", original, 0, train=True)
    second = normalize("code", original, 1, train=True)
    assert first["task_id"] != second["task_id"]
    assert json.loads(first["reference_json"])["id"] == "duplicate"


def test_domain_expansion_and_nontraining_eval_split():
    names = expand_benchmarks("math,code,instruction_following,alfworld,webshop,searchqa")
    assert len(names) == 14
    assert names[:5] == ["gsm8k", "math500", "aime24", "aime25", "hmmt25"]
    assert expand_benchmarks("HumanEval+,code")[0] == "humaneval_plus"
    assert normalize("ifeval", {"key": 1, "prompt": "no commas"}, 0, train=False)["data_source"] == "ifeval"


def test_paper_columns_weighted_overall_and_both_webshop_metrics():
    metrics = {"task_score": .75, "success_rate": .5}
    assert paper_columns("webshop", metrics, full=True) == {"Score": 75, "Acc.": 50}
    search = {"sources": {"nq": {"em": .6}, "bamboogle": {"em": .2}}, "em_micro": .52}
    assert paper_columns("searchqa", search, full=False)["Overall"] == 52
    assert alfworld_category("/train/pick_two_obj_and_place-Apple-None-DiningTable-1/trial/game.tw-pddl") == "Pick2"
    with pytest.raises(ValueError, match="six task categories"):
        paper_columns("alfworld", {"categories": {}, "success_rate": 0}, full=True)


@pytest.mark.parametrize("override", [None, 2048])
def test_rollout_capacity_uses_final_lengths(tmp_path, override):
    args = parser().parse_args(["train", "--project-root", str(tmp_path), "--student", str(tmp_path / "student"), "--domains", "math,code",
                               "--teacher", f"math={tmp_path / 'teacher'}", "--teacher", f"code={tmp_path / 'teacher2'}",
                               "--prompt-length", "8192", *([] if override is None else ["--response-length", str(override)])])
    routes = [DomainRoute(domain, str(tmp_path / domain)) for domain in (
        "math", "code", "instruction_following", "alfworld", "webshop", "searchqa")]
    config = make_config(args, routes)
    expected = {"math": override or 4096, "code": override or 16384,
                "instruction_following": override or 4096, "alfworld": 512, "webshop": 512, "searchqa": 512}
    assert dict(config.mopd.domain_response_lengths) == expected
    assert config.actor_rollout_ref.rollout.prompt_length == 8192
    assert config.data.max_response_length == config.actor_rollout_ref.rollout.response_length == max(expected.values())
    assert config.actor_rollout_ref.rollout.max_model_len == 8192 + max(expected.values())
    assert config.data.train_batch_size == 32
    assert config.trainer.total_training_steps == 300


@pytest.mark.parametrize("saved_method,current_method", [("eopd", "eopd"), *LEGACY_METHOD_NAMES.items()])
def test_retention_keeps_corrupt_incomplete_and_foreign_checkpoints(tmp_path, saved_method, current_method):
    from opd.training.mopd_runner import prune_checkpoints

    identity = {"world_size": 1, "student": "/student", "method": current_method}
    saved_identity = {**identity, "method": saved_method}
    for step in range(1, 9):
        checkpoint = tmp_path / f"global_step_{step}"
        hf = checkpoint / "actor/huggingface"
        hf.mkdir(parents=True)
        for name in ("config.json", "tokenizer_config.json", "tokenizer.json"):
            (hf / name).write_text("{}")
        (hf / "model.safetensors").write_bytes(b"fixture")
        for kind in ("model", "optim", "extra_state"):
            (checkpoint / "actor" / f"{kind}_world_size_1_rank_0.pt").write_bytes(b"fixture")
        (checkpoint / "runner.json").write_text(json.dumps({"step": step, "identity": saved_identity}))
    (tmp_path / "global_step_3/actor/huggingface/config.json").write_text("{")
    (tmp_path / "global_step_4/runner.json").write_text("[]")
    (tmp_path / "global_step_5/actor/optim_world_size_1_rank_0.pt").unlink()
    (tmp_path / "global_step_6/runner.json").write_text(json.dumps({"step": 6, "identity": {"world_size": 2}}))
    for step, method in ((7, "aopd"), (8, [])):
        (tmp_path / f"global_step_{step}/runner.json").write_text(
            json.dumps({"step": step, "identity": {**saved_identity, "method": method}}))
    prune_checkpoints(tmp_path, 1, identity)
    assert not (tmp_path / "global_step_1").exists()
    assert all((tmp_path / f"global_step_{step}").exists() for step in range(2, 9))


def test_interrupted_download_resumes_without_publishing_partial_file(tmp_path, monkeypatch):
    from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
    import threading
    from opd.benchmarks.datasets import download

    monkeypatch.delenv("AGENTIC_OPD_OFFLINE", raising=False)
    payload = b"0123456789abcdef" * (3 * 65536)
    seen = []
    target = tmp_path / "download.jsonl"

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            header = self.headers.get("Range")
            seen.append(header)
            start = int(header.removeprefix("bytes=").removesuffix("-")) if header else 0
            self.send_response(206 if header else 200)
            self.send_header("Content-Length", str(len(payload) - start))
            if header:
                self.send_header("Content-Range", f"bytes {start}-{len(payload)-1}/{len(payload)}")
            self.end_headers()
            if len(seen) == 1:
                self.wfile.write(payload[:1048576])
                self.wfile.flush()
                self.close_connection = True
            else:
                assert not target.exists()
                self.wfile.write(payload[start:])

        def log_message(self, *args):
            pass

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    monkeypatch.setenv("NO_PROXY", "127.0.0.1")
    monkeypatch.setenv("no_proxy", "127.0.0.1")
    try:
        download(f"http://127.0.0.1:{server.server_port}/file", target)
        assert target.read_bytes() == payload
        assert seen[1] == "bytes=1048576-"
    finally:
        server.shutdown()
        server.server_close()


def test_local_search_session_bypasses_outbound_proxy():
    from agent_system.environments.env_package.search.third_party.skyrl_gym.tools.search import SearchToolGroup
    session = SearchToolGroup._get_shared_session("http://127.0.0.1:18081")
    assert session.trust_env is False
