"""Asset validation and small, deterministic benchmark input preparation."""

from collections import Counter
import json
import os
from pathlib import Path

from .config import build_benchmark_config, canonicalize_benchmark, SEARCH_TEST_SOURCES


def _local_path(path: Path, root: Path, *, required: bool = True) -> Path:
    resolved = path.expanduser().resolve()
    if not resolved.is_relative_to(root):
        raise ValueError(f"Benchmark asset escapes project_root: {path} -> {resolved}")
    if required and not resolved.exists():
        raise FileNotFoundError(f"Missing benchmark asset: {resolved}; run project asset preparation first")
    return resolved


def _file(path: Path, root: Path) -> dict:
    resolved = _local_path(path, root)
    if not resolved.is_file() or resolved.stat().st_size == 0:
        raise ValueError(f"Empty or invalid benchmark asset: {resolved}")
    return {"path": str(resolved), "bytes": resolved.stat().st_size}


def validate_benchmark_assets(
    name: str, project_root: str | Path, *, check_retriever: bool = False,
    search_url: str = "http://127.0.0.1:18081/retrieve",
) -> dict:
    """Check real assets and report data identity; never download or start a service."""
    name = canonicalize_benchmark(name)
    root = Path(project_root).expanduser().resolve()
    report = {"benchmark": name, "project_root": str(root), "files": []}
    if name == "alfworld":
        base = root / "data" / "alfworld"
        report["protocol"] = "Self-Distillation-AgentRL: ALFWorld text, all 140 seen evaluation games"
        counts = {}
        for split in ("train", "valid_seen", "valid_unseen"):
            directory = _local_path(base / "json_2.1.1" / split, root)
            game_count = 0

            def _scan_games(curr: Path) -> None:
                nonlocal game_count
                with os.scandir(curr) as it:
                    for entry in it:
                        if entry.is_symlink():
                            _local_path(Path(entry.path), root)
                        if entry.is_dir(follow_symlinks=False):
                            _scan_games(Path(entry.path))
                        elif entry.name == "game.tw-pddl" and entry.is_file(follow_symlinks=False):
                            game_count += 1

            _scan_games(directory)
            if not game_count:
                raise FileNotFoundError(f"No compiled ALFWorld games in {directory}")
            counts[split] = game_count
        if counts["train"] != 3553:
            raise ValueError(f"Expected ALFWorld training pool of 3553 games, found {counts['train']}")
        if counts["valid_unseen"] != 134:
            raise ValueError(f"Expected ALFWorld unseen split of 134 games, found {counts['valid_unseen']}")
        if counts["valid_seen"] != 140:
            raise ValueError(f"Expected ALFWorld seen split of 140 games, found {counts['valid_seen']}")
        report["split_counts"] = counts
        for relative in ("logic/alfred.pddl", "logic/alfred.twl2"):
            report["files"].append(_file(base / relative, root))
    elif name == "webshop":
        base = root / "data" / "webshop"
        for filename in ("items_shuffle_1000.json", "items_ins_v2_1000.json", "items_human_ins.json"):
            report["files"].append(_file(base / filename, root))
        with (base / "items_shuffle_1000.json").open() as stream:
            count = len(json.load(stream))
        if count != 1000:
            raise ValueError(f"WebShop small profile requires 1000 products, found {count}")
        index_dir = _local_path(base / "indexes", root)
        segments = sorted(index_dir.glob("segments_*"))
        if not segments:
            raise FileNotFoundError(f"Missing WebShop Lucene index in {index_dir}")
        report["files"].extend(_file(path, root) for path in segments)
        report.update({"protocol": "WebShop 1k products (small), test goal IDs 0..499",
                       "product_count": count, "test_goal_pool_size": 500})
    else:
        import pyarrow.parquet as pq

        base = root / "data" / "searchR1_processed_direct"
        report["protocol"] = "Search-R1 QA family, NQ/HotpotQA train and seven test sources; not Jeopardy SearchQA"
        report["dataset_origin"] = "PeterJinGo/nq_hotpotqa_train"
        report["split_counts"] = {}
        for split in ("train", "test"):
            path = base / f"{split}.parquet"
            report["files"].append(_file(path, root))
            table = pq.read_table(path, columns=["data_source"])
            counts = dict(Counter(table.column("data_source").to_pylist()))
            report["split_counts"][split] = {"total": len(table), "sources": counts}
            expected = SEARCH_TEST_SOURCES if split == "test" else {"hotpotqa": 90447, "nq": 79168}
            if counts != expected:
                raise ValueError(f"Search-R1 {split} dataset differs from the declared benchmark: {counts}")
        for path in (root / "data/searchR1/e5_Flat.index", root / "data/searchR1/corpus_arrow/state.json",
                     root / "data/searchR1/corpus_arrow/dataset_info.json",
                     root / "models/e5-base-v2/config.json"):
            report["files"].append(_file(path, root))
        state = json.loads((root / "data/searchR1/corpus_arrow/state.json").read_text())
        for shard in state["_data_files"]:
            report["files"].append(_file(root / "data/searchR1/corpus_arrow" / shard["filename"], root))
        if check_retriever:
            from .retrieval import check_retriever as health
            report["retriever"] = health(search_url)
    return report


def prepare_benchmark_data(
    name: str, project_root: str | Path, profile: str = "smoke", **config_kwargs,
) -> dict:
    """Create task-count rows or genuine Search-R1 subsets in the project only.

    ALFWorld/WebShop obtain tasks from environment reset; their parquet rows are
    modality/count placeholders and require no unrelated Geometry3K download.
    """
    import tempfile
    import pyarrow as pa
    import pyarrow.parquet as pq

    name = canonicalize_benchmark(name)
    root = Path(project_root).expanduser().resolve()
    config = build_benchmark_config(name, root, profile, **config_kwargs)
    seed = config["env"]["seed"]
    if name == "searchqa" and profile == "standard":
        from .agentrl_protocol import prepare_search_eval
        prepare_search_eval(root)
        for key in ("train_files", "val_files"):
            _file(Path(config["data"][key]), root)
        return config
    for split, path_key, batch_key in (("train", "train_files", "train_batch_size"),
                                      ("test", "val_files", "val_batch_size")):
        path = _local_path(Path(config["data"][path_key]), root, required=False)
        count = config["data"][batch_key]
        if name != "searchqa" and path.is_file():
            try:
                if pq.read_metadata(path).num_rows == count:
                    continue
            except (OSError, pa.ArrowInvalid):
                pass  # Rebuild unreadable placeholders from the deterministic rows below.
        path.parent.mkdir(parents=True, exist_ok=True)
        if name == "searchqa":
            import numpy as np
            source = _local_path(root / "data/searchR1_processed_direct" / f"{split}.parquet", root)
            table = pq.read_table(source)
            if count > len(table):
                raise ValueError(f"Requested {count} {split} examples from {len(table)} Search-R1 rows")
            indices = np.random.RandomState(seed).choice(len(table), count, replace=False)
            table = table.take(pa.array(indices))
        else:
            table = pa.Table.from_pylist([
                {"data_source": name, "prompt": [{"role": "user", "content": ""}],
                 "ability": "agent", "extra_info": {"split": split, "index": index}}
                for index in range(count)
            ])
        # Atomic replace avoids exposing a half-written parquet to concurrent readers.
        with tempfile.NamedTemporaryFile(dir=path.parent, prefix=path.name + ".", suffix=".tmp", delete=False) as stream:
            temporary = Path(stream.name)
        try:
            pq.write_table(table, temporary)
            temporary.replace(path)
        finally:
            temporary.unlink(missing_ok=True)
    return config
