"""GPU selection controls the automatic count for both MOPD launch modes."""

import os

import pytest

from opd.launch import configure_gpus
from opd.mopd import parser


@pytest.mark.parametrize("command", ["train", "eval"])
@pytest.mark.parametrize("selection,options,expected_visible,expected_count", [
    ({}, [], "0", 1),
    ({"GPU_ID": "3"}, [], "3", 1),
    ({"GPU_ID": "0,2"}, [], "0,2", 2),
    ({"CUDA_VISIBLE_DEVICES": "1,3,5,7"}, [], "1,3,5,7", 4),
    ({"GPU_ID": "0,2", "CUDA_VISIBLE_DEVICES": "7"}, [], "0,2", 2),
    ({"GPU_ID": " 0, 2 "}, [], "0,2", 2),
    ({"GPU_ID": "GPU-aaa,GPU-bbb"}, [], "GPU-aaa,GPU-bbb", 2),
    ({"GPU_ID": "0,2"}, ["--gpus", "1"], "0,2", 1),
    ({"GPU_ID": "0,2"}, ["--gpus=1"], "0,2", 1),
])
def test_gpu_defaults_and_explicit_overrides(monkeypatch, command, selection, options, expected_visible, expected_count):
    monkeypatch.setattr(os, "environ", dict(selection))
    arguments = (["train", "--student", "/student", "--domains", "math", "--teacher", "math=/teacher"]
                 if command == "train" else ["eval", "--model", "/model"])
    args = parser(default_gpus=None).parse_args(arguments + options)
    configure_gpus(args)
    assert args.gpus == expected_count
    assert os.environ["CUDA_VISIBLE_DEVICES"] == expected_visible


@pytest.mark.parametrize("visible,options", [
    ("", []), ("-1", []), ("0,", []), ("0,,1", []), ("0,0", []),
    ("all", []), ("0", ["--gpus", "2"]),
])
def test_invalid_selection_fails_before_starting_workers(monkeypatch, visible, options):
    monkeypatch.setattr(os, "environ", {"CUDA_VISIBLE_DEVICES": visible})
    args = parser(default_gpus=None).parse_args(["eval", "--model", "/model", *options])
    with pytest.raises(ValueError):
        configure_gpus(args)
