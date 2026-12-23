"""Renamed baseline identities remain usable through both CLIs and resume."""

from copy import deepcopy
import importlib

import pytest

from opd.cli import DEFAULT_METHODS, matrix, parser as opd_parser
from opd.config import build_config
from opd.method_names import DEFAULT_METHOD, LEGACY_METHOD_NAMES
from opd.methods import get_method, list_methods
from opd.mopd import parser as mopd_parser
from opd.training.mopd_runner import make_config, verify_resume_identity
from opd.training.schedule import DomainRoute


@pytest.mark.parametrize("old,new", LEGACY_METHOD_NAMES.items())
def test_discovery_and_legacy_lookup_share_one_canonical_method(old, new):
    assert old not in list_methods()
    assert new in list_methods()
    legacy, current = get_method(old), get_method(new)
    assert type(legacy) is type(current)
    assert legacy.name == legacy.label == new
    assert type(current).__module__ == f"opd.methods.{new}"
    assert importlib.import_module(f"opd.methods.{new}") is not None


@pytest.mark.parametrize("old,new", LEGACY_METHOD_NAMES.items())
def test_both_entry_points_write_canonical_config_names(tmp_path, old, new):
    common = ["train", "--project-root", str(tmp_path), "--student", "/student", "--method", old]
    single = opd_parser().parse_args([*common, "--teacher", "/teacher"])
    multi = mopd_parser().parse_args([*common, "--domains", "math", "--teacher", "math=/teacher"])
    assert single.method == multi.method == new
    for config in (build_config(single), make_config(multi, [DomainRoute("math", "/teacher")])):
        assert config.actor_rollout_ref.opd.method == new
        assert config.actor_rollout_ref.opd.method_label == new
    # Programmatic callers may still pass a legacy name without argparse.
    single.method = old
    assert build_config(single).actor_rollout_ref.opd.method == new


def test_defaults_and_matrix_use_only_canonical_names():
    assert opd_parser().parse_args(["list"]).method == DEFAULT_METHOD
    multi = mopd_parser().parse_args(["train", "--student", "/student", "--domains", "math", "--teacher", "math=/teacher"])
    assert multi.method == DEFAULT_METHOD
    assert not set(LEGACY_METHOD_NAMES) & set(DEFAULT_METHODS.split(","))
    assert set(LEGACY_METHOD_NAMES.values()) <= set(DEFAULT_METHODS.split(","))


def test_matrix_rejects_duplicate_methods_under_old_and_new_names():
    args = opd_parser().parse_args(["matrix", "--teacher", "/teacher", "--students", "/student",
                                   "--methods", f"vanilla_opd,{DEFAULT_METHOD}", "--dry-run"])
    with pytest.raises(ValueError, match="duplicate entries"):
        matrix(args)


@pytest.mark.parametrize("old,new", LEGACY_METHOD_NAMES.items())
def test_mopd_resume_accepts_rename_but_rejects_other_identity_changes(old, new):
    saved = {"method": old, "method_options": [], "batch_size": 32, "routes": [{"domain": "math", "teacher": "/teacher"}]}
    before = deepcopy(saved)
    current = {**saved, "method": new}
    verify_resume_identity(saved, current)
    assert saved == before
    for change in ({"method": "eopd"}, {"batch_size": 64}, {"method_options": ["clip_epsilon=0.1"]}):
        with pytest.raises(ValueError, match="identity differs"):
            verify_resume_identity(saved, {**current, **change})
