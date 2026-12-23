"""Pure configuration construction: no downloads, services, or filesystem writes."""

from pathlib import Path

SEARCH_TEST_SOURCES = {
    "popqa": 14267, "2wikimultihopqa": 12576, "triviaqa": 11313,
    "hotpotqa": 7405, "nq": 3610, "musique": 2417, "bamboogle": 125,
}


def canonicalize_benchmark(name: str) -> str:
    key = name.lower().replace("-", "").replace("_", "")
    aliases = {"alfworld": "alfworld", "webshop": "webshop",
               "searchqa": "searchqa", "search": "searchqa", "searchr1": "searchqa"}
    if key not in aliases:
        raise ValueError(f"Unknown benchmark {name!r}; choose alfworld, webshop, searchqa")
    return aliases[key]


def build_benchmark_config(
    name: str,
    project_root: str | Path,
    profile: str = "smoke",
    *,
    seed: int = 42,
    train_batch_size: int | None = None,
    val_batch_size: int | None = None,
    search_url: str | None = None,
    rollout_n: int | None = None,
) -> dict:
    """Return an env/data config fragment compatible with SDAR ``make_envs``.

    ``project_root`` is the asset/run root (the parent of this repository), not the
    code directory. Standard ALFWorld validates all 140 seen games exactly
    once; a smaller explicit validation batch selects a fixed subset. Standard
    Search-QA evaluates the fixed 3,125-question AgentRL subset in batches.
    Call ``prepare_benchmark_data`` before constructing a data loader.
    """
    name = canonicalize_benchmark(name)
    if profile not in {"smoke", "standard"}:
        raise ValueError("profile must be 'smoke' or 'standard'")
    root = Path(project_root).expanduser().resolve()
    smoke = profile == "smoke"
    train_n = (1 if smoke else 32) if train_batch_size is None else train_batch_size
    defaults = {"alfworld": 140, "webshop": 128, "searchqa": 512}
    val_n = (1 if smoke else defaults[name]) if val_batch_size is None else val_batch_size
    group_n = 1 if rollout_n is None else rollout_n
    for label, value in (("train_batch_size", train_n), ("val_batch_size", val_n), ("rollout_n", group_n)):
        if isinstance(value, bool) or not isinstance(value, int) or value < 1:
            raise ValueError(f"{label} must be a positive integer")
    if name == "alfworld" and val_n > 140:
        raise ValueError("ALFWorld seen evaluation contains 140 games; val_batch_size cannot exceed 140")
    if name == "webshop" and val_n > 500:
        raise ValueError("WebShop test goal pool has 500 entries")
    data_dir = root / "cache" / "benchmark_inputs" / name
    train_file = data_dir / f"train_{train_n}.parquet"
    val_file = data_dir / f"test_{val_n}.parquet"
    if name == "searchqa":
        source = root / "data" / "searchR1_processed_direct"
        if smoke:
            train_file = data_dir / f"train_seed{seed}_n{train_n}.parquet"
            val_file = data_dir / f"test_seed{seed}_n{val_n}.parquet"
        else:
            train_file = source / "train.parquet"
            val_file = root / "data/mopd/eval/searchqa.parquet"
    env = {
        "env_name": {"alfworld": "alfworld/AlfredTWEnv", "webshop": "Webshop", "searchqa": "search"}[name],
        "seed": seed, "max_steps": {"alfworld": 50, "webshop": 15, "searchqa": 4}[name],
        "history_length": 4 if name == "searchqa" else 2,
        "resources_per_worker": {"num_cpus": 0.1, "num_gpus": 0},
        "rollout": {"n": group_n, "stop": ["</search>", "</answer>"] if name == "searchqa" else []},
        "alfworld": {"eval_dataset": "eval_in_distribution",
                     "data_root": str(root / "data" / "alfworld"),
                     "fixed_eval_tasks": True, "fixed_eval_seed": seed},
        "webshop": {"use_small": True, "human_goals": False,
                    "data_root": str(root / "data" / "webshop"),
                    "catalog_seed": None,
                    "fixed_eval_tasks": True, "fixed_eval_seed": 1000},
        "search": {"search_url": search_url or "http://127.0.0.1:18081/retrieve",
                   "topk": 3, "timeout": 300, "log_requests": False,
                   "strict_retrieval": True},
    }
    return {
        "data": {
            "train_files": str(train_file), "val_files": str(val_file),
            "train_batch_size": train_n, "val_batch_size": val_n,
            "max_prompt_length": 2048 if name == "alfworld" else 4096,
            "max_response_length": 128 if smoke else 512,
            "truncation": "left" if name == "searchqa" else "error",
            "return_raw_chat": True, "filter_overlong_prompts": True,
            "apply_chat_template_kwargs": {"enable_thinking": False},
        },
        "env": env,
    }
