import numpy as np
import pytest

from opd.benchmarks.catalog import expand_benchmarks
from opd.training.schedule import DomainRoute, parse_routes, route_for_step, sample_indices, verify_resume_routes, schedule_identity


def test_routing_continues_global_cycle_after_resume():
    routes = [DomainRoute(name, f"/{name}") for name in ("math", "code", "alfworld")]
    assert [route_for_step(routes, s).domain for s in range(1, 8)] == ["math", "code", "alfworld", "math", "code", "alfworld", "math"]
    assert route_for_step(routes, 5).domain == "code"
    verify_resume_routes(schedule_identity(routes), routes)
    with pytest.raises(ValueError, match="order/teacher"):
        verify_resume_routes(schedule_identity(routes), routes[::-1])


def test_random_sampling_is_reproducible_bounded_and_step_specific():
    args = dict(pool_size=169615, batch_size=32, seed=42, domain_index=2)
    first = sample_indices(**args, step=3)
    again = sample_indices(**args, step=3)
    other = sample_indices(**args, step=6)
    assert np.array_equal(first, again)
    assert not np.array_equal(first, other)
    assert len(set(first)) == 32
    assert first.min() >= 0 and first.max() < args["pool_size"]
    assert first.max() > 32


def test_custom_teacher_order_and_invalid_overrides(tmp_path):
    routes = parse_routes("webshop,alfworld", ["alfworld=/a", "webshop=/b"], require_models=False)
    assert routes == [DomainRoute("webshop", "/b"), DomainRoute("alfworld", "/a")]
    with pytest.raises(ValueError, match="inactive"):
        parse_routes("math", ["code=/b"], require_models=False)
    with pytest.raises(ValueError, match="once"):
        parse_routes("search,searchqa", [], require_models=False)
    with pytest.raises(ValueError, match="Duplicate"):
        parse_routes("math", ["math=/a", "math=/b"], require_models=False)


def test_training_requires_complete_teacher_mapping_before_model_loading(tmp_path):
    with pytest.raises(ValueError, match="missing: code, alfworld"):
        parse_routes("math,code,alfworld", ["math=/nonexistent"])
    routes = parse_routes("webshop,alfworld", ["alfworld=/a", "webshop=/b"], require_models=False)
    assert routes == [DomainRoute("webshop", "/b"), DomainRoute("alfworld", "/a")]


@pytest.mark.parametrize("arguments", [[], ["--domains", "math"], ["--teacher", "math=/a"]])
def test_training_cli_requires_domains_and_teachers(arguments):
    from opd.mopd import parser
    with pytest.raises(SystemExit) as error:
        parser().parse_args(["train", "--student", "/student", *arguments])
    assert error.value.code == 2


def test_doctor_uses_explicit_models():
    from opd.mopd import parser
    with pytest.raises(SystemExit):
        parser().parse_args(["doctor"])
    args = parser().parse_args(["doctor", "--student", "/student", "--domains", "math", "--teacher", "math=/teacher"])
    assert args.student == "/student" and args.teacher == ["math=/teacher"]


def test_eval_expansion_preserves_order_and_is_separate_from_training():
    assert expand_benchmarks("math,humaneval+,ifeval,math500") == [
        "gsm8k", "math500", "aime24", "aime25", "hmmt25", "humaneval_plus", "ifeval"]
    assert len(expand_benchmarks("all")) == 14
