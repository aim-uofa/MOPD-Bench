"""Startup and official graders work from source inside the repository."""

import json
from pathlib import Path
import runpy
import sys

from opd.runtime import CODE_ROOT, PROJECT_ROOT


def test_bundled_sources_match_pinned_manifest():
    verify = runpy.run_path(str(CODE_ROOT / "scripts/verify_vendored.py"))["verify"]
    result = verify()
    assert set(result) == {"IFBench", "LiveCodeBench"}
    assert all(entry["ok"] for entry in result.values())
    assert not list((CODE_ROOT / "third_party").rglob(".git"))


def test_internal_bootstrap_keeps_assets_in_project_root():
    bootstrap = runpy.run_path(str(CODE_ROOT / "bootstrap/bootstrap.py"))
    assert bootstrap["ROOT"] == PROJECT_ROOT
    assert bootstrap["STATUS"] == CODE_ROOT / "bootstrap/status.json"
    assert bootstrap["ENVIRONMENT"] == PROJECT_ROOT / "conda-envs/mopd_eval"
    assert bootstrap["ARCHIVE"] == PROJECT_ROOT / "conda-envs-pack/mopd_eval.tar.gz"
    assert bootstrap["ARCHIVE_MANIFEST"] == PROJECT_ROOT / "conda-envs-pack/manifest.json"



def test_if_grader_uses_bundled_package_with_independent_asset_root(tmp_path):
    from opd.benchmarks.grading import grade_instructions, load_if_evaluator

    records = [{"task_id": str(i), "response": response,
                "reference": {"prompt": "Reply in lowercase.", "instruction_id_list": ["change_case:english_lowercase"],
                              "kwargs": [{}]}}
               for i, response in enumerate(["hello world", "HELLO WORLD"])]
    result = grade_instructions(records, tmp_path)
    assert result["prompt_strict"] == .5 and result["instruction_strict"] == .5
    evaluator = load_if_evaluator(tmp_path)
    assert Path(evaluator.__file__).is_relative_to(CODE_ROOT / "third_party/IFBench")
    imported = [module for name, module in sys.modules.items() if name == "ifbench" or name.startswith("ifbench.")]
    assert imported
    assert all(Path(module.__file__).is_relative_to(CODE_ROOT / "third_party/IFBench") for module in imported)
    assert not (tmp_path / "references").exists()


def test_lcb_grader_checks_public_and_private_tests_from_bundled_code(tmp_path):
    from opd.benchmarks.grading import grade_livecodebench

    reference = {"question_title": "Increment", "question_content": "Print n + 1.", "platform": "atcoder",
                 "question_id": "fixture", "contest_id": "fixture", "contest_date": "2025-01-01T00:00:00",
                 "starter_code": "", "difficulty": "easy", "metadata": "{}",
                 "public_test_cases": json.dumps([{"input": "1\n", "output": "2\n", "testtype": "stdin"}]),
                 "private_test_cases": json.dumps([{"input": "5\n", "output": "6\n", "testtype": "stdin"}])}
    records = [{"task_id": "correct", "reference": reference, "response": "```python\nprint(int(input()) + 1)\n```"},
               {"task_id": "public-only", "reference": reference, "response": "```python\nprint(2)\n```"}]
    result = grade_livecodebench(records, tmp_path, processes=1, timeout=2)
    assert result["pass@1"] == .5
    assert [row["correct"] for row in result["details"]] == [True, False]
    source = sys.modules["lcb_runner.evaluation.compute_code_generation_metrics"].__file__
    assert Path(source).is_relative_to(CODE_ROOT / "third_party/LiveCodeBench")
    assert not (tmp_path / "references").exists()
