"""Compare the accelerated LCB scheduler against the pinned official grader."""

import base64
import json
import multiprocessing
import pickle
import zlib

import pytest

from opd.benchmarks import lcb_grading
from opd.benchmarks.grading import grade, use_bundled_grader


def record(task_id, code, *, functional=False, compressed=False):
    tests = [{"input": "1\n", "output": "2\n", "testtype": "functional" if functional else "stdin"},
             {"input": "5\n", "output": "6\n", "testtype": "functional" if functional else "stdin"}]
    if functional:
        for test in tests:
            test["input"] = test["input"].strip()
    private = json.dumps(tests[1:])
    if compressed:
        private = base64.b64encode(zlib.compress(pickle.dumps(private))).decode()
    reference = {"question_title": "Increment", "question_content": "Return n + 1.", "platform": "atcoder",
                 "question_id": task_id, "contest_id": "fixture", "contest_date": "2025-01-01T00:00:00",
                 "starter_code": "", "difficulty": "easy",
                 "metadata": json.dumps({"func_name": "increment"}) if functional else "{}",
                 "public_test_cases": json.dumps(tests[:1]), "private_test_cases": private}
    return {"task_id": task_id, "reference": reference, "response": f"```python\n{code}\n```"}


def official(records):
    use_bundled_grader("LiveCodeBench", "lcb_runner")
    from lcb_runner.benchmarks.code_generation import CodeGenerationProblem
    from lcb_runner.evaluation import codegen_metrics
    from lcb_runner.lm_styles import LMStyle
    from lcb_runner.utils.extraction_utils import extract_code

    return codegen_metrics([CodeGenerationProblem(**row["reference"]).get_evaluation_sample() for row in records],
                           [[extract_code(row["response"], LMStyle.OpenAIChat)] for row in records],
                           k_list=[1], num_process_evaluate=2, timeout=1)


def test_matches_official_public_private_functional_failure_timeout_and_order(tmp_path, monkeypatch):
    monkeypatch.setenv("OPD_LCB_WORKERS", "2")
    records = [record("ok", "print(int(input()) + 1)", compressed=True),
               record("private-fails", "print(2)"),
               record("function", "class Solution:\n    def increment(self, n):\n        return n + 1", functional=True),
               record("exception", "raise ValueError('bad')"),
               record("syntax", "this is not python !"),
               record("timeout", "while True:\n    pass"),
               record("nofence", "print(2)"),
               record("last-fence", "print(2)")]
    records[-2]["response"] = "print(int(input()) + 1)"
    records[-1]["response"] += "\n```python\nprint(int(input()) + 1)\n```"
    metrics, expected, metadata = official(records)
    # A generator exercises the same bounded streaming path used by the CLI.
    result = lcb_grading.grade_livecodebench(iter(records), tmp_path, timeout=1)
    assert result["official_metrics"] == metrics
    assert result["pass@1"] == metrics["pass@1"] == 3 / 8
    assert [row["task_id"] for row in result["details"]] == [row["task_id"] for row in records]
    for i, row in enumerate(result["details"]):
        assert row["test_results"] == expected[i][0]
        actual_meta = json.loads(row["metadata"][0])
        expected_meta = json.loads(metadata[i][0])
        actual_meta.pop("execution time", None)
        expected_meta.pop("execution time", None)
        assert actual_meta == expected_meta
        assert row["num_tests"] == 2
    assert result["grading"]["workers"] == 2
    assert result["grading"]["max_in_flight"] == 4
    assert result["grading"]["timeout_seconds"] == 1
    assert not list(tmp_path.iterdir())  # No cached model judgments or new asset preparation.


def test_child_crash_and_global_timeout_fail_and_are_reaped(tmp_path):
    before = {p.pid for p in multiprocessing.active_children()}
    records = [record("crash", "import os\nos._exit(23)"),
               record("watchdog", "import signal\nsignal.signal(signal.SIGALRM, signal.SIG_IGN)\nwhile True:\n    pass")]
    result = lcb_grading.grade_livecodebench(records, tmp_path, processes=2, timeout=1)
    assert result["pass@1"] == 0
    for row in result["details"]:
        assert row["test_results"] == [-2]
        assert json.loads(row["metadata"][0])["error_code"] == -5
    assert "exitcode=23" in result["details"][0]["metadata"][0]
    assert "global test timeout" in result["details"][1]["metadata"][0]
    assert {p.pid for p in multiprocessing.active_children()} == before


def test_livecodebench_dispatch_streams_and_rejects_duplicate_or_empty(tmp_path, monkeypatch):
    monkeypatch.setenv("OPD_LCB_WORKERS", "1")
    row = record("same", "print(int(input()) + 1)")
    with pytest.raises(ValueError, match="Duplicate"):
        grade("livecodebench_v5", iter([row, row]), tmp_path)
    with pytest.raises(ValueError, match="nonempty"):
        grade("livecodebench_v6", iter([]), tmp_path)


@pytest.mark.parametrize("value", ["0", "-1", "oops"])
def test_invalid_workers(value, monkeypatch):
    monkeypatch.setenv("OPD_LCB_WORKERS", value)
    with pytest.raises(ValueError):
        lcb_grading.worker_count()


def test_worker_count_is_affinity_bounded_and_explicit_override_wins(monkeypatch):
    monkeypatch.setattr(lcb_grading.os, "sched_getaffinity", lambda pid: {0, 1, 2})
    monkeypatch.delenv("OPD_LCB_WORKERS", raising=False)
    assert lcb_grading.worker_count() == 3
    monkeypatch.setenv("OPD_LCB_WORKERS", "100")
    assert lcb_grading.worker_count() == 3
    assert lcb_grading.worker_count(1) == 1
