"""Math-Verify parity, adaptive scheduling, and timeout diagnostics."""

import copy
import logging

import pytest

pytest.importorskip("math_verify")

from opd.benchmarks import math_grading
from opd.benchmarks.grading import grade


def sample(task, answer, response):
    return {"task_id": task, "reference": {"answer": answer}, "response": response}


def original_outcomes(records):
    from math_verify import parse, verify, LatexExtractionConfig, ExprExtractionConfig

    output = []
    for row in records:
        gold = str(row["reference"]["answer"])
        if "####" in gold:
            gold = gold.rsplit("####", 1)[1].strip().replace(",", "")
        config = [LatexExtractionConfig(), ExprExtractionConfig()]
        parsed_gold = parse("\\boxed{" + gold + "}", extraction_config=config)
        assert parsed_gold
        predicted = parse(row["response"], extraction_config=config)
        output.append(bool(verify(parsed_gold, predicted)))
    return output


@pytest.mark.parametrize("workers", [None, "1", "2"])
def test_serial_and_parallel_match_original_and_preserve_order(workers, monkeypatch, tmp_path):
    if workers is None:
        monkeypatch.delenv("OPD_MATH_WORKERS", raising=False)
    else:
        monkeypatch.setenv("OPD_MATH_WORKERS", workers)
    rows = [sample("fraction", r"\frac{1}{2}", r"Thus $\boxed{0.5}$"),
            sample("gsm", "work\n#### 1,234", r"\boxed{1234}"),
            sample("wrong", "42", r"\boxed{43}"),
            sample("empty", "3", ""),
            sample("symbolic", "2*x", r"\boxed{x+x}"),
            sample("multiple", "5", r"First \boxed{4}. Final answer is $\boxed{5}$.")]
    expected = original_outcomes(rows)
    before = copy.deepcopy(rows)
    result = grade("math500", rows, tmp_path)
    assert rows == before
    assert [row["task_id"] for row in result["details"]] == [row["task_id"] for row in rows]
    assert [row["correct"] for row in result["details"]] == expected
    assert result["accuracy"] == sum(expected) / len(rows)
    assert result["grading"]["workers"] == (2 if workers == "2" else 1)
    assert result["grading"]["parsing_timeout_seconds"] == 5
    assert result["grading"]["comparison_timeout_seconds"] == 5
    assert not any(result["grading"]["timeouts"].values())
    assert all(row["timing"]["total_seconds"] >= 0 for row in result["details"])


def test_repetitive_answers_select_pool_but_do_not_edit_input(monkeypatch):
    monkeypatch.delenv("OPD_MATH_WORKERS", raising=False)
    monkeypatch.setattr(math_grading, "worker_count", lambda: 2)
    repeated = "A lengthy explanation. " * 1000 + r"\boxed{9}" * 40
    rows = [sample("a", "9", repeated), sample("b", "2", r"\boxed{2}")]
    original = math_grading._parallel_results
    seen = []

    def inspect(jobs, workers):
        jobs = list(jobs)
        seen.extend(jobs)
        yield from original(jobs, workers)

    monkeypatch.setattr(math_grading, "_parallel_results", inspect)
    result = math_grading.grade_math(rows)
    assert result["grading"]["strategy"] == "repetitive_answers"
    assert seen[0][1]["response"] == repeated
    assert [row["correct"] for row in result["details"]] == original_outcomes(rows)


def test_serial_budget_switches_remaining_questions_without_regrading(monkeypatch):
    monkeypatch.delenv("OPD_MATH_WORKERS", raising=False)
    monkeypatch.setattr(math_grading, "worker_count", lambda: 2)
    monkeypatch.setattr(math_grading, "SERIAL_BUDGET_SECONDS", 0)
    rows = [sample(str(i), str(i), str(i)) for i in range(4)]
    original = math_grading._parallel_results
    submitted = []

    def inspect(jobs, workers):
        jobs = list(jobs)
        submitted.extend(index for index, row in jobs)
        yield from original(jobs, workers)

    monkeypatch.setattr(math_grading, "_parallel_results", inspect)
    result = math_grading.grade_math(rows)
    assert submitted == [1, 2, 3]
    assert result["grading"]["strategy"] == "serial_budget_exceeded"
    assert result["accuracy"] == 1


def test_actual_parse_timeout_keeps_official_failure_and_short_log(caplog, monkeypatch):
    import math_verify.parser
    import time

    # Exercise the official signal timer with a deliberately slow extraction;
    # neither the timeout exception nor the production limit is mocked.
    response = (r"\boxed{26.40}" + "\n\n") * 3000
    original = math_verify.parser.extract_target_from_pred

    def slow_prediction(pred, *args, **kwargs):
        if pred == response:
            time.sleep(10)
        return original(pred, *args, **kwargs)

    monkeypatch.setattr(math_verify.parser, "extract_target_from_pred", slow_prediction)
    row = sample("repeated", "26.40", response)
    caplog.set_level(logging.WARNING, logger="math_verify.parser")
    _, result = math_grading._grade_one(0, row)
    assert not result["correct"] and not result["prediction_parsed"]
    assert result["timeouts"]["prediction_parse"] == 1
    assert result["timing"]["prediction_parse_seconds"] >= 4.5
    assert "repeated: prediction_parse timed out (5s limit)" in caplog.text
    assert "\\boxed" not in caplog.text
    assert not any(isinstance(f, math_grading._TimeoutDiagnostics)
                   for f in logging.getLogger("math_verify.parser").filters)


def test_invalid_gold_fails_instead_of_becoming_wrong_answer(monkeypatch):
    monkeypatch.setenv("OPD_MATH_WORKERS", "2")
    with pytest.raises(ValueError, match="Cannot parse benchmark reference"):
        math_grading.grade_math([sample("bad", "", "1"), sample("ok", "1", "1")])


@pytest.mark.parametrize("value", ["0", "-1", "1.5", "oops"])
def test_invalid_worker_count(value, monkeypatch):
    monkeypatch.setenv("OPD_MATH_WORKERS", value)
    with pytest.raises(ValueError):
        math_grading.worker_count()


def test_empty_and_duplicate_records_are_rejected():
    with pytest.raises(ValueError, match="nonempty"):
        math_grading.grade_math([])
    with pytest.raises(ValueError, match="unique"):
        math_grading.grade_math([sample("same", "1", "1")] * 2)
