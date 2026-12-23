#!/usr/bin/env python3
"""Real CPU environment reset/step checks (no model, optimizer, or fake services)."""

import argparse
import json
import os
from pathlib import Path
import sys
import time
import traceback

CODE_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(CODE_ROOT))
sys.dont_write_bytecode = True


def _check_text(observations):
    if not observations.get("text") or not all(isinstance(text, str) and text for text in observations["text"]):
        raise AssertionError("Environment produced an empty or malformed text observation")


def _exercise(manager, name, kwargs, root):
    observations, infos = manager.reset(kwargs)
    _check_text(observations)
    first_info = infos[0]
    if name == "alfworld":
        admissible = first_info.get("admissible_commands", [])
        if not admissible:
            raise AssertionError("Real ALFWorld reset has no admissible commands")
        command = next((x for x in admissible if x.startswith("go to ")), admissible[0])
        actions = [f"<think>Check one legal environment transition.</think><action>{command}</action>"]
    elif name == "webshop":
        actions = ["<think>Search the product catalog.</think><action>search[shirt]</action>"]
    else:
        question = kwargs[0]["question"]
        actions = [f"<think>Retrieve supporting evidence.</think><search>{question}</search>"]
    next_obs, rewards, dones, step_infos = manager.step(actions)
    _check_text(next_obs)
    if not bool(step_infos[0].get("is_action_valid", False)):
        raise AssertionError("The legal smoke action was rejected by the shared action parser")
    result = {"reset_task_id": first_info.get("task_id", first_info.get("extra.gamefile")),
              "reset_observation_chars": len(observations["text"][0]),
              "step_observation_chars": len(next_obs["text"][0]),
              "action": actions[0], "reward": float(rewards[0]), "done": bool(dones[0])}
    if name == "webshop":
        clickables = step_infos[0]["available_actions"]["clickables"]
        product = next((str(item) for item in clickables if len(str(item)) == 10 and str(item).lower().startswith("b")), None)
        if product is None:
            raise AssertionError(f"Real WebShop Lucene search returned no clickable product: {clickables}")
        detail, _, _, detail_info = manager.step([f"<think>Inspect a returned product.</think><action>click[{product}]</action>"])
        _check_text(detail)
        result["clicked_product"] = product
        result["detail_chars"] = len(detail["text"][0])
    elif name == "searchqa":
        if "Doc 1:" not in next_obs["text"][0]:
            raise AssertionError("Search-QA step did not contain a real retrieved document")
        targets = kwargs[0]["ground_truth"]["target"]
        target = targets if isinstance(targets, str) else targets[0]
        _, answer_rewards, answer_dones, _ = manager.step([f"<answer>{target}</answer>"])
        if not bool(answer_dones[0]) or float(answer_rewards[0]) != 1.0:
            raise AssertionError("Real Search-R1 exact-match reward did not accept the known target")
        result["scoring_check"] = "known target accepted; scripted check, not model performance"
        result["data_source"] = kwargs[0]["data_source"]
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("benchmarks", nargs="*", default=["alfworld", "webshop", "searchqa"])
    parser.add_argument("--project-root", type=Path, default=CODE_ROOT.parent)
    parser.add_argument("--search-url", default="http://127.0.0.1:18081/retrieve")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    from opd.runtime import configure_paths, ray_environment, ray_job_temp_dir, within_workspace
    root = configure_paths(args.project_root)
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    os.chdir(CODE_ROOT)
    from opd.benchmarks import canonicalize_benchmark, prepare_benchmark_data, validate_benchmark_assets
    import ray
    from omegaconf import OmegaConf
    import pyarrow.parquet as pq
    from agent_system.environments.env_manager import make_envs

    output = within_workspace(args.output or root / "results/benchmark_smoke" / f"env_{time.strftime('%Y%m%d_%H%M%S')}.json", root)
    output.parent.mkdir(parents=True, exist_ok=True)
    report = {"scope": "real CPU reset/step and scoring; no model or training",
              "python": sys.executable, "code_root": str(CODE_ROOT), "benchmarks": {}, "ok": False}
    # The process owns this local Ray instance. It never stops an existing cluster.
    ray_started = False
    try:
        for benchmark in args.benchmarks:
            name = canonicalize_benchmark(benchmark)
            record = {"ok": False}
            report["benchmarks"][name] = record
            managers = []
            try:
                record["assets"] = validate_benchmark_assets(name, root, check_retriever=name == "searchqa", search_url=args.search_url)
                fragment = prepare_benchmark_data(name, root, "smoke", search_url=args.search_url)
                config = OmegaConf.create(fragment)
                if not ray_started and name != "searchqa":
                    ray.init(address="local", num_cpus=4, num_gpus=0, include_dashboard=False,
                             object_store_memory=100 * 1024 * 1024, _temp_dir=ray_job_temp_dir(),
                             runtime_env={"env_vars": ray_environment()})
                    ray_started = True
                train, val = make_envs(config)
                managers = [train, val]
                for split, manager, file_key in (("train", train, "train_files"), ("eval", val, "val_files")):
                    kwargs = pq.read_table(config.data[file_key]).slice(0, 1).to_pylist()[0].get("env_kwargs")
                    reset_kwargs = [kwargs] if kwargs is not None else None
                    record[split] = _exercise(manager, name, reset_kwargs, root)
                if name in {"alfworld", "webshop"}:
                    _, repeated = val.reset(None)
                    repeated_id = repeated[0].get("task_id", repeated[0].get("extra.gamefile"))
                    if repeated_id != record["eval"]["reset_task_id"]:
                        raise AssertionError("Evaluation task identity changed between resets")
                    record["fixed_eval_identity"] = True
                record["ok"] = True
            except Exception as exc:
                record["error"] = f"{type(exc).__name__}: {exc}"
                record["traceback"] = traceback.format_exc()
            finally:
                for manager in managers:
                    try:
                        manager.close()
                    except Exception as exc:
                        record.setdefault("cleanup_errors", []).append(str(exc))
                        record["ok"] = False
                output.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n")
        report["ok"] = all(item["ok"] for item in report["benchmarks"].values())
    finally:
        if ray_started:
            ray.shutdown()
        output.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n")
    print(json.dumps({"ok": report["ok"], "report": str(output),
                      "benchmarks": {key: {"ok": value["ok"], "error": value.get("error")} for key, value in report["benchmarks"].items()}}, indent=2))
    if not report["ok"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
