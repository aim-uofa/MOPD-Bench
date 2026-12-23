"""Explicit output paths and console logging preserve run boundaries."""

import json
import os
from pathlib import Path
import subprocess
import sys

import pytest

from opd.benchmarks.catalog import DOMAIN_BENCHMARKS
from opd.mopd import parser
from opd.runtime import CODE_ROOT, configure_mopd_outputs, run_output_directory
from opd.training.mopd_runner import make_config
from opd.training.schedule import DomainRoute


@pytest.mark.parametrize("explicit", [False, True])
def test_training_config_records_final_directories_without_creating_them(tmp_path, explicit):
    arguments = ["train", "--project-root", str(tmp_path), "--student", "/student",
                 "--domains", "math", "--teacher", "math=/teacher", "--run_name", "experiment"]
    output = tmp_path / ("custom-results" if explicit else "train_details/experiment")
    checkpoints = tmp_path / ("custom-checkpoints" if explicit else "checkpoints/experiment")
    if explicit:
        arguments += ["--output-dir", str(output), "--checkpoint-dir", str(checkpoints)]
    config = make_config(parser().parse_args(arguments), [DomainRoute("math", "/teacher")])
    assert config.opd_run.output_dir == str(output)
    assert config.trainer.default_local_dir == str(checkpoints)
    assert config.opd_run.run_name == "experiment"
    assert not output.exists() and not checkpoints.exists()


def test_output_override_still_requires_absolute_project_path(tmp_path):
    with pytest.raises(ValueError, match="absolute"):
        run_output_directory("relative", tmp_path / "default", tmp_path)
    with pytest.raises(ValueError, match="inside"):
        run_output_directory(tmp_path.parent / "outside", tmp_path / "default", tmp_path)
    (tmp_path / "linked").symlink_to(tmp_path.parent, target_is_directory=True)
    with pytest.raises(ValueError, match="inside"):
        run_output_directory(tmp_path / "linked/escape", tmp_path / "default", tmp_path)


def test_eval_writes_custom_directory_and_refuses_to_overwrite(tmp_path, monkeypatch):
    from opd.benchmarks import eval_runner

    output = tmp_path / "custom-results"
    args = parser().parse_args(["eval", "--project-root", str(tmp_path), "--model", "/model",
                               "--output-dir", str(output), "--run-name", "label"])
    # Exercise the real output/report lifecycle without loading models or data.
    events = []

    class Backend:
        def __init__(self, *args):
            events.append("start")

        def close(self):
            events.append("close")

    monkeypatch.setattr(eval_runner, "configure_paths", lambda root: Path(root))
    monkeypatch.setattr(eval_runner, "InferenceBackend", Backend)
    monkeypatch.setattr(eval_runner, "evaluate_single", lambda *args: [
        {"columns": {"accuracy": 50.0}, "full_coverage": True}])
    assert eval_runner.run(args, ["gsm8k"], Path("/model")) == output
    saved = json.loads((output / "config.json").read_text())
    assert saved["output_dir"] == str(output) and saved["run_name"] == "label"
    assert saved["benchmark_batch_sizes"] == {"gsm8k": "all"}
    assert saved["num_seeds"] == 1 and saved["seeds"] == [0]
    assert json.loads((output / "status.json").read_text())["status"] == "completed"
    report = (output / "report.json").read_text()
    assert json.loads(report)["gsm8k"]["columns_percent"]["accuracy"]["mean"] == 50.0
    assert (output / "table.csv").is_file()
    with pytest.raises(FileExistsError):
        eval_runner.run(args, ["gsm8k"], Path("/model"))
    assert (output / "report.json").read_text() == report
    assert events == ["start", "close"]


@pytest.mark.parametrize("command,seed_count", [("train", None), ("eval", None), ("eval", 3)])
@pytest.mark.parametrize("exit_code", [0, 23])
def test_example_forwards_portable_model_paths_options_and_failure(tmp_path, command, seed_count, exit_code):
    source = CODE_ROOT / f"scripts/{command}_mopd_example.sh"
    project = tmp_path / "relocated project"
    scripts = project / "MOPD-Bench/scripts"
    scripts.mkdir(parents=True)
    script = scripts / source.name
    text = source.read_text()
    if command == "eval":
        # Users enable individual model blocks by commenting out other runs.
        # Exercise all ten examples (including the separate SearchQA rerun)
        # in the temporary copy only.
        text = "\n".join(line[2:] if line.startswith(("# bash ", "#   ")) else line
                         for line in text.splitlines()) + "\n"
    script.write_text(text)
    (scripts / "mopd.sh").write_text(
        f"#!/usr/bin/env bash\nprintf '<%s>\\n' \"$@\"\nexit {exit_code}\n")
    seed_options = [] if seed_count is None else ["--num-seeds", str(seed_count)]
    result = subprocess.run(["bash", str(script), *seed_options, "--gpus", "2", "--run_name", "custom"],
                            text=True, capture_output=True, cwd=tmp_path, env=dict(os.environ), timeout=15)
    assert result.returncode == exit_code
    assert f"<{project}/models/pretrained_models/Qwen3.5-2B>" in result.stdout
    if command == "train" or exit_code:
        assert result.stdout.endswith("<--gpus>\n<2>\n<--run_name>\n<custom>\n")
    if command == "train":
        assert result.stdout.count("<--teacher>") == 6
        assert f"<math={project}/models/teacher_models/Qwen3.5-2B-GRPO-math>" in result.stdout
    else:
        calls = [parser().parse_args(["eval", *[line[1:-1] for line in block.splitlines()]])
                 for block in result.stdout.split("<eval>\n")[1:]]
        assert len(calls) == (1 if exit_code else 10)
        assert all(call.run_name == "custom" for call in calls[:3])
        assert all(call.gpus == 2 for call in calls)
        defaults = [1, 8, 1, 1, 8, 1, 1, 1, 1, 1]
        assert all(call.num_seeds == (default if seed_count is None else seed_count)
                   for call, default in zip(calls, defaults))
        teachers = (("math_1", "math", ("gsm8k", "math500")),
                    ("math_2", "math", ("aime24", "aime25", "hmmt25")),
                    *((domain, folder, DOMAIN_BENCHMARKS[domain]) for domain, folder in (
                        ("code", "code"), ("instruction_following", "instruction_following"),
                        ("alfworld", "ALFWorld"), ("webshop", "WebShop"), ("searchqa", "SearchQA"))))
        for call, (name, folder, benchmarks) in zip(calls[3:], teachers):
            assert call.model == str(project / f"models/teacher_models/Qwen3.5-2B-GRPO-{folder}")
            assert call.benchmarks == ",".join(benchmarks)
            assert call.run_name == f"eval_teacher_qwen3.5-2b_{name}"
        # Pretrained blocks accept the shared override; teachers retain
        # distinct fixed names. The real launcher rejects reusing a result dir.
        assert len({call.run_name for call in calls[3:]}) == len(calls[3:])
    assert "<--output-dir>" not in result.stdout and "<--checkpoint-dir>" not in result.stdout


@pytest.mark.parametrize("command", ["train", "eval"])
@pytest.mark.parametrize("exit_code", [0, 23])
def test_launcher_logs_both_streams_and_preserves_failure(tmp_path, command, exit_code):
    project = tmp_path / "relocated project"
    worker = tmp_path / "fake worker.sh"
    worker.write_text(
        "#!/usr/bin/env bash\nprintf 'standard output\\n'\nprintf 'standard error\\n' >&2\n"
        "printf '<devices=%s>\\n' \"$CUDA_VISIBLE_DEVICES\"\n"
        f"printf '<%s>\\n' \"$@\"\nexit {exit_code}\n")
    worker.chmod(0o755)
    arguments = [command, "--project-root", str(project), "--run_name", "group/run $(touch BAD) `touch BAD2`"]
    arguments += (["--student", "/student", "--domains", "math", "--teacher", "math=/teacher"]
                  if command == "train" else ["--model", "/model", "--benchmarks", "gsm8k"])
    # Run the real argument parsing and shell/tee pipeline with a tiny worker,
    # so logging and failure propagation are checked without starting a GPU.
    driver = f"import sys; from opd.launch import main; sys.executable = {str(worker)!r}; main()"
    result = subprocess.run([sys.executable, "-B", "-c", driver, *arguments], text=True, capture_output=True,
                            cwd=tmp_path, env=dict(os.environ, PYTHONPATH=str(CODE_ROOT), GPU_ID="0,2"), timeout=15)
    assert result.returncode == exit_code
    assert "<--gpus>\n<2>" in result.stdout and "<devices=0,2>" in result.stdout
    log_paths = [Path(line.removeprefix("Console log: ")) for line in result.stdout.splitlines()
                 if line.startswith("Console log: ")]
    assert len(log_paths) == 1
    assert log_paths[0] == project / "logs" / command / "group/run $(touch BAD) `touch BAD2`/console.log"
    log = log_paths[0].read_text()
    for message in ("standard output", "standard error"):
        assert message in result.stdout and message in log
    base = "train_details" if command == "train" else "results_eval"
    assert f"<{project}/{base}/group/run $(touch BAD) `touch BAD2`>" in result.stdout
    assert not (tmp_path / "BAD").exists() and not (tmp_path / "BAD2").exists()
    if command == "train":
        assert f"<{project}/checkpoints/group/run $(touch BAD) `touch BAD2`>" in result.stdout


@pytest.mark.parametrize("command", ["train", "eval"])
def test_generated_run_name_is_stable_across_launcher_and_runner(tmp_path, command):
    arguments = [command, "--project-root", str(tmp_path)]
    arguments += (["--student", "/student", "--domains", "math", "--teacher", "math=/teacher"]
                  if command == "train" else ["--model", "/model"])
    args = parser().parse_args(arguments)
    log = configure_mopd_outputs(args)
    name = args.run_name
    assert log == tmp_path / "logs" / command / name / "console.log"
    assert configure_mopd_outputs(args) == log and args.run_name == name
    assert Path(args.output_dir).name == name
    if command == "train":
        assert Path(args.checkpoint_dir).name == name
    assert list(tmp_path.iterdir()) == []


@pytest.mark.parametrize("name", ["", " ", "/absolute", "..", "group/../../escape", "group/../escape"])
def test_run_name_cannot_escape_generated_directories(tmp_path, name):
    args = parser().parse_args(["eval", "--model", "/model", "--project-root", str(tmp_path), "--run_name", name])
    with pytest.raises(ValueError, match="Run name"):
        configure_mopd_outputs(args)
    assert list(tmp_path.iterdir()) == []
