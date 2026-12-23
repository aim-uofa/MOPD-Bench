"""Differential extraction and real CPU worker/cache integration checks."""

import copy
import random
import pytest

pytest.importorskip("evalplus")

from opd.benchmarks import code_extraction, evalplus_grading


@pytest.mark.parametrize("text", [
    "", "one line", "\n\n", "x=1\n\n\n", "x = 1 \\\n\n\n",
    "```python\nx=1\n```", 'x="""\n```\n"""',
    "# one\n# two\n    x=1", "    # one\n    # two\n    x=1",
    "def f():\n    return 1\n```\ndef f():\n    return 2",
    "```python\ndef f():\n    return 1\n```\nprose ?\n```python\ndef f():\n    return 2\n```",
    "\n@decorator\ndef f():\n    return 3\n\ntrailing prose",
])
def test_extraction_matches_upstream_edge_cases(text):
    from evalplus.sanitize import code_extract

    assert code_extraction.code_extract(text) == code_extract(text)


def test_random_intervals_match_upstream_tie_breaks_and_invalid_python():
    from evalplus.sanitize import code_extract

    rng = random.Random(17)
    parts = ["", " ", "# hi", "```", "```python", "x=1", "    x=2", "def f():", "    return 1",
             '"""', "'''", 'x="""', '""" + """', "x = 1 \\", "@wrap", "if True:", ")", "(",
             ":", "?", "$", "\\", "\t# comment", "I'll provide the standard solution.",
             "Given the mathematical reality, the sum is 33.", 's = "unterminated']
    for _ in range(1500):
        text = "\n".join(rng.choices(parts, k=rng.randrange(1, 14)))
        assert code_extraction.code_extract(text) == code_extract(text), repr(text)


def test_long_repetition_is_pruned_without_changing_solution(monkeypatch):
    import evalplus.syncheck
    from evalplus.sanitize import sanitize

    block = "```python\ndef f(x):\n    return x + 1\n```\n"
    prose = "Given the mathematical reality, the answer is clear.\nI'll provide the standard solution.\n"
    trailing = "```python\ndef f(x):\n    \"\"\"Unclosed trailing docstring"
    text = (block + prose) * 400 + trailing
    expected = sanitize(block, entrypoint="f")
    original = evalplus.syncheck.syntax_check
    calls = []

    def count(code):
        calls.append(len(code))
        return original(code)

    monkeypatch.setattr(evalplus.syncheck, "syntax_check", count)
    assert code_extraction.sanitize(text, entrypoint="f") == expected
    assert len(calls) < 5000  # The exhaustive scan would parse ~2 million intervals.


def test_sanitize_keeps_upstream_dependency_filtering_and_does_not_patch_globals():
    import importlib
    module = importlib.import_module("evalplus.sanitize")
    original = module.code_extract
    text = "```python\nimport math\ndef helper(x):\n    return math.sqrt(x)\ndef f(x):\n    return helper(x)\ndef unused():\n    return 0\n```"
    assert code_extraction.sanitize(text, "f") == module.sanitize(text, "f")
    assert module.code_extract is original


def problem(task="HumanEval/0"):
    return dict(task_id=task, prompt="", canonical_solution="def f(x):\n    return x + 1\n",
                entry_point="f", base_input=[[1], [2]], plus_input=[[0], [-4], [10]], atol=0)


def test_reference_cache_hit_corruption_and_namespace_invalidation(tmp_path, monkeypatch):
    from evalplus.gen import util

    original = util.trusted_exec
    calls = []

    def record(*args, **kwargs):
        calls.append(args)
        return original(*args, **kwargs)

    monkeypatch.setattr(util, "trusted_exec", record)
    expected, hit = evalplus_grading.reference_outputs(problem(), "humaneval", tmp_path / "revision1")
    assert not hit and len(calls) == 2
    again, hit = evalplus_grading.reference_outputs(problem(), "humaneval", tmp_path / "revision1")
    assert hit and again == expected and len(calls) == 2
    next((tmp_path / "revision1").glob("*.pkl")).write_bytes(b"interrupted or corrupt cache")
    _, hit = evalplus_grading.reference_outputs(problem(), "humaneval", tmp_path / "revision1")
    assert not hit and len(calls) == 4
    _, hit = evalplus_grading.reference_outputs(problem(), "humaneval", tmp_path / "revision2")
    assert not hit and len(calls) == 6
    assert not list(tmp_path.rglob("*.tmp"))


def test_parallel_workers_preserve_order_scores_full_tests_and_cache(tmp_path, monkeypatch):
    import evalplus.data

    problems = {f"HumanEval/{i}": problem(f"HumanEval/{i}") for i in range(3)}
    monkeypatch.setattr(evalplus.data, "get_human_eval_plus", lambda: problems)
    monkeypatch.setattr(evalplus.data, "get_human_eval_plus_hash", lambda: "test-dataset-v1")
    monkeypatch.setenv("OPD_EVALPLUS_WORKERS", "2")
    rows = [dict(task_id=k, response="def f(x):\n    return x + 1") for k in problems]
    rows[1]["response"] = "def f(x):\n    return 0"
    original = copy.deepcopy(rows)
    result = evalplus_grading.grade_evalplus(rows, "humaneval_plus", tmp_path)
    assert rows == original
    assert [d["task_id"] for d in result["details"]] == list(problems)
    assert [d["correct"] for d in result["details"]] == [True, False, True]
    assert result["pass@1"] == pytest.approx(2 / 3)
    assert result["base_pass@1"] == pytest.approx(2 / 3)
    assert all(d["base_tests"] == 2 and d["plus_tests"] == 3 for d in result["details"])
    assert result["grading"]["reference_cache_hits"] == 0
    assert all(d["timing"]["total_seconds"] >= 0 for d in result["details"])
    assert all(d["base_status"] in {"pass", "fail"} for d in result["details"])
    second = evalplus_grading.grade_evalplus(rows, "humaneval_plus", tmp_path)
    assert second["grading"]["reference_cache_hits"] == 3
    assert second["pass@1"] == result["pass@1"]


@pytest.mark.parametrize("value", ["0", "-1", "oops"])
def test_invalid_worker_count(value, monkeypatch):
    monkeypatch.setenv("OPD_EVALPLUS_WORKERS", value)
    with pytest.raises(ValueError):
        evalplus_grading.worker_count()
