"""Model selection always comes from explicit filesystem paths."""

from pathlib import Path
import sys

import pytest

from opd.models import resolve_model
from opd.training.schedule import parse_routes


@pytest.mark.parametrize("value", [None, "", " ", "0.8b", "2b", "4b", "self", "org/model"])
def test_resolver_rejects_missing_paths_and_aliases(value):
    with pytest.raises(ValueError, match="absolute"):
        resolve_model(value)


@pytest.mark.parametrize("relative_export", [".", "actor/huggingface", "huggingface"])
def test_explicit_checkpoint_paths_resolve_hf_exports(tmp_path, relative_export):
    checkpoint = tmp_path / "checkpoint"
    export = checkpoint / relative_export
    export.mkdir(parents=True)
    (export / "config.json").write_text("{}")
    assert resolve_model(checkpoint, require=True) == export.resolve()


def test_resolver_checks_existence_and_expands_home(tmp_path):
    with pytest.raises(FileNotFoundError, match="config.json"):
        resolve_model(tmp_path / "missing", require=True)
    assert resolve_model("~/checkpoint") == Path.home() / "checkpoint"


def test_teacher_mapping_never_falls_back_to_defaults():
    with pytest.raises(ValueError, match="missing: math"):
        parse_routes("math", [], require_models=False)
    with pytest.raises(ValueError, match="aliases are not supported"):
        parse_routes("math", ["math=2b"], require_models=False)


@pytest.mark.parametrize("command,arguments", [
    ("train", ["--domains", "math", "--teacher", "math=/teacher"]),
    ("doctor", ["--domains", "math", "--teacher", "math=/teacher"]),
    ("eval", []),
])
def test_mopd_requires_explicit_model_argument(command, arguments):
    from opd.mopd import parser
    with pytest.raises(SystemExit) as error:
        parser().parse_args([command, *arguments])
    assert error.value.code == 2


@pytest.mark.parametrize("option", ["--student", "--teacher", "--reference"])
def test_legacy_model_arguments_reject_aliases(option):
    from opd.cli import parser
    from opd.config import build_config
    args = parser().parse_args(["train", "--student", "/student", "--teacher", "/teacher", option, "2b"])
    with pytest.raises(ValueError, match="aliases are not supported"):
        build_config(args)


@pytest.mark.parametrize("field", ["actor_rollout_ref.model.path", "actor_rollout_ref.opd.teacher_path",
                                    "actor_rollout_ref.opd.reference_path"])
def test_shared_overrides_cannot_reintroduce_aliases(field):
    from opd.cli import parser
    from opd.config import build_config
    args = parser().parse_args(["train", "--student", "/student", "--teacher", "/teacher", "--set", f"{field}=2b"])
    with pytest.raises(ValueError, match="aliases are not supported"):
        build_config(args)


@pytest.mark.parametrize("command", ["train", "eval", "smoke", "matrix"])
def test_legacy_execution_requires_explicit_model_paths(monkeypatch, command):
    from opd.cli import main
    monkeypatch.setattr(sys, "argv", ["opd", command])
    with pytest.raises(SystemExit) as error:
        main()
    assert error.value.code == 2


@pytest.mark.parametrize("command", ["prepare", "doctor"])
def test_legacy_asset_commands_do_not_select_models(tmp_path, monkeypatch, command):
    from opd.cli import main
    import opd.config
    monkeypatch.setattr(sys, "argv", ["opd", command, "--project-root", str(tmp_path), "--dry-run"])
    monkeypatch.setattr(opd.config, "build_config", lambda *a: pytest.fail("asset commands must not select models"))
    assert main() == 0
