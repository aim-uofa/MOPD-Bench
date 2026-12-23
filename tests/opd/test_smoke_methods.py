"""Exercise the unattended suite with tiny subprocesses, without using a GPU."""

import json
import os
from pathlib import Path
import shlex
import shutil
import signal
import subprocess
import sys
import time

import pytest

from opd.training import smoke_methods as suite


def test_default_plan_keeps_full_training_settings_without_validation_or_checkpoints(tmp_path):
    from opd.methods import get_method, list_methods
    from opd.mopd import parser
    plan = suite.build_plan(suite.parser().parse_args([]), tmp_path)
    assert plan["devices"] == "0,1"
    builtin_methods = {name for name in list_methods()
                       if get_method(name).__class__.__module__.startswith("opd.methods.")}
    assert len(plan["runs"]) == 10
    assert {run["method"] for run in plan["runs"]} == builtin_methods
    assert plan["suite_name"].startswith("mopd_methods_7steps_")
    for run in plan["runs"]:
        args = parser().parse_args(run["command"][2:])
        assert args.gpus == 2 and args.steps == 7 and args.batch_size == 32 and args.top_k == 32
        assert args.no_save and args.val_every is None and args.resume is None
        assert args.response_length is None and args.agent_response_length == 512
        assert args.prompt_length == 98304 and args.gpu_memory_utilization == .45
        assert args.domains == ",".join(suite.DOMAINS) and len(args.teacher) == 6
        needs_reference = ("reference_log_probs" in get_method(run["method"]).requirements
                           or run["method"] in {"mopd_router", "trust_mopd"})
        assert args.reference == (args.student if needs_reference else None)


def test_explicit_all_and_mixed_method_subset(tmp_path):
    plan = suite.build_plan(suite.parser().parse_args(["--methods", "all"]), tmp_path)
    assert [run["method"] for run in plan["runs"]] == list(suite.METHODS)
    plan = suite.build_plan(suite.parser().parse_args([
        "--methods", "vanilla_opd_sampled_token, exopd, trust_mopd",
    ]), tmp_path)
    assert [run["method"] for run in plan["runs"]] == ["vanilla_opd_sampled_token", "exopd", "trust_mopd"]


@pytest.mark.parametrize("options", [
    ["--devices", ""], ["--devices", "2,2"], ["--devices", "2,02"], ["--devices", "-1"],
    ["--methods", "unknown"], ["--methods", "latent_mopd,latent_mopd"],
    ["--methods", "topd"], ["--methods", "all,eopd"],
    ["--suite-name", "../escape"], ["--suite-name", "/absolute"],
])
def test_reject_invalid_plans(options, tmp_path):
    with pytest.raises(ValueError):
        suite.build_plan(suite.parser().parse_args(options), tmp_path)


def test_relocated_shell_dry_run_creates_no_run_directories(tmp_path):
    code = tmp_path / "moved workspace/MOPD-Bench"
    for name in ("scripts", "bootstrap", "opd/training"):
        (code / name).mkdir(parents=True)
    shutil.copy2(suite.CODE_ROOT / "scripts/test_mopd_methods.sh", code / "scripts")
    shutil.copy2(suite.__file__, code / "opd/training")
    (code / "bootstrap/paths.sh").write_text(":\n")
    env = dict(os.environ, GPU_ID="0", CUDA_VISIBLE_DEVICES="1",
               PATH=str(Path(sys.executable).parent) + os.pathsep + os.environ["PATH"])
    result = subprocess.run(["bash", str(code / "scripts/test_mopd_methods.sh"), "--dry-run", "--suite-name", "dry"],
                            env=env, text=True, capture_output=True, timeout=15)
    assert result.returncode == 0, result.stderr
    plan = json.loads(result.stdout)
    assert plan["project_root"] == str(code.parent) and plan["devices"] == "0,1"
    assert len(plan["runs"]) == 10
    assert not (code.parent / "logs").exists() and not (code.parent / "train_details").exists()


FAKE_WORKER = r'''
import json, os, signal, sys, time
from pathlib import Path
def option(name):
    return sys.argv[sys.argv.index(name) + 1]
root, name, method = Path(option('--project-root')), option('--run-name'), option('--method')
directory = root / 'train_details' / name
directory.mkdir(parents=True)
log = root / 'logs/train' / name / 'console.log'
log.parent.mkdir(parents=True, exist_ok=True)
log.write_text(json.dumps({'devices': os.environ['CUDA_VISIBLE_DEVICES'], 'GPU_ID': os.environ['GPU_ID']}))
if os.environ.get('SUITE_TEST_BLOCK'):
    def interrupt(*args):
        (directory / 'status.json').write_text(json.dumps({'status': 'failed', 'step': 0, 'error': 'interrupted'}))
        sys.exit(130)
    signal.signal(signal.SIGINT, interrupt)
    (root / 'child_started').write_text(str(os.getpid()))
    time.sleep(120)
steps = int(option('--steps'))
failed = method == os.environ.get('SUITE_TEST_FAIL')
actual = steps - int(failed)
with (directory / 'metrics.jsonl').open('w') as stream:
    for step in range(1, actual + 1):
        stream.write(json.dumps({'phase':'train', 'step':step, 'domain':option('--domains').split(',')[(step-1) % 6],
            'time/step':.001, 'time/update':.0004, 'time/teacher_in_update':.0003,
            'valid_tokens':32, 'optimizer_updates':1, 'loss':.1}) + '\n')
if method == 'trust_mopd':
    (directory / 'calibration.json').write_text(json.dumps({'seconds':.001}))
(directory / 'status.json').write_text(json.dumps({'status':'failed' if failed else 'completed', 'step':actual}))
sys.exit(17 if failed and not os.environ.get('SUITE_TEST_FALSE_SUCCESS') else 0)
'''


def fake_plan(tmp_path, *options):
    root = tmp_path / "workspace with spaces"
    code = root / "MOPD-Bench"
    (code / "scripts").mkdir(parents=True)
    worker = code / "worker.py"
    worker.write_text(FAKE_WORKER)
    (code / "scripts/mopd.sh").write_text(f'#!/usr/bin/env bash\nexec {shlex.quote(sys.executable)} {shlex.quote(str(worker))} "$@"\n')
    args = suite.parser().parse_args(["--suite-name", "test", *options])
    plan = suite.build_plan(args, root, code)
    for path in plan["model_paths"]:
        path = Path(path)
        path.mkdir(parents=True)
        (path / "config.json").write_text("{}")
    return plan


@pytest.mark.parametrize("stop", [False, True])
@pytest.mark.parametrize("failed_method", ["eopd", "mopd_router"])
def test_failed_method_is_preserved_and_continuation_is_explicit(tmp_path, monkeypatch, stop, failed_method):
    plan = fake_plan(tmp_path)
    monkeypatch.setenv("SUITE_TEST_FAIL", failed_method)
    failed_index = suite.METHODS.index(failed_method)
    expected = (["completed"] * failed_index + ["failed"]
                + ["not_run" if stop else "completed"] * (len(suite.METHODS) - failed_index - 1))
    monkeypatch.setenv("GPU_ID", "0")
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "1")
    assert suite.execute(plan, stop_on_error=stop) == 1
    summary = json.loads((Path(plan["report_dir"]) / "summary.json").read_text())
    assert summary["status"] == "failed"
    assert [run["status"] for run in summary["runs"]] == expected
    failed = summary["runs"][failed_index]
    assert failed["exit_code"] == 17 and failed["completed_steps"] == 6
    for run in summary["runs"]:
        if run["status"] == "not_run":
            continue
        assert json.loads(Path(run["console_log"]).read_text()) == {"devices": "0,1", "GPU_ID": "0,1"}
        # Nested teacher-in-update timing must not inflate step/wall totals.
        assert run["train_step_seconds"] == pytest.approx(.001 * run["completed_steps"])
        assert run["wall_seconds"] == pytest.approx(run["train_step_seconds"] + (run["calibration_seconds"] or 0) + run["other_wall_seconds"])
    assert not list(Path(plan["project_root"]).rglob("*.pt"))


def test_success_and_no_overwrite(tmp_path):
    plan = fake_plan(tmp_path)
    assert suite.execute(plan) == 0
    assert plan["status"] == "completed"
    assert all(run["completed_steps"] == 7 for run in plan["runs"])
    assert all(run["by_domain"]["math"]["steps"] == 2 for run in plan["runs"])
    assert (Path(plan["report_dir"]) / "steps.csv").read_text().count("\n") == 1 + 7 * len(suite.METHODS)
    with pytest.raises(FileExistsError):
        suite.execute(plan)


def test_zero_exit_cannot_hide_incomplete_training(tmp_path, monkeypatch):
    plan = fake_plan(tmp_path, "--methods", "latent_mopd")
    monkeypatch.setenv("SUITE_TEST_FAIL", "latent_mopd")
    monkeypatch.setenv("SUITE_TEST_FALSE_SUCCESS", "1")
    assert suite.execute(plan) == 1
    assert plan["runs"][0]["exit_code"] == 0 and plan["runs"][0]["status"] == "failed"


def test_interrupt_stops_owned_child_and_does_not_launch_remaining_methods(tmp_path):
    plan = fake_plan(tmp_path)
    root = Path(plan["project_root"])
    command = [sys.executable, "-c",
               "import json,sys; from opd.training.smoke_methods import execute; sys.exit(execute(json.loads(sys.argv[1])))",
               json.dumps(plan)]
    process = subprocess.Popen(command, env=dict(os.environ, SUITE_TEST_BLOCK="1", PYTHONPATH=str(suite.CODE_ROOT)),
                               stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, text=True, start_new_session=True)
    try:
        deadline = time.monotonic() + 15
        while not (root / "child_started").exists():
            assert process.poll() is None
            assert time.monotonic() < deadline
            time.sleep(.02)
        child = int((root / "child_started").read_text())
        process.send_signal(signal.SIGINT)
        assert process.wait(timeout=15) == 130
        summary = json.loads((Path(plan["report_dir"]) / "summary.json").read_text())
        assert summary["status"] == "interrupted"
        assert [run["status"] for run in summary["runs"]] == ["interrupted"] + ["not_run"] * (len(suite.METHODS) - 1)
        with pytest.raises(ProcessLookupError):
            os.kill(child, 0)
    finally:
        if process.poll() is None:
            process.terminate()
            process.wait(timeout=15)
        process.stderr.close()
