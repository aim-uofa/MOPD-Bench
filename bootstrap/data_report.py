#!/usr/bin/env python3
"""Summarize copied model and dataset identities without model/GPU execution."""
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import pyarrow.parquet as pq

bootstrap = Path(__file__).resolve().parent
root = bootstrap.parent.parent
report = {"created_at_utc": datetime.now(timezone.utc).isoformat(), "models": [], "datasets": []}
for config_file in sorted((root / "models").rglob("config.json")):
    model = config_file.parent
    name = str(model.relative_to(root / "models"))
    config = json.loads((model / "config.json").read_text())
    text = config.get("text_config", config)
    shards = sorted(path.name for path in model.glob("*.safetensors"))
    index_file = model / "model.safetensors.index.json"
    missing = []
    if index_file.is_file():
        index = json.loads(index_file.read_text())
        missing = sorted({name for name in index["weight_map"].values() if not (model / name).is_file()})
    if missing:
        raise RuntimeError(f"Missing model shards under {model}: {missing}")
    report["models"].append({
        "name": name, "path": str(model), "architectures": config.get("architectures"),
        "model_type": config.get("model_type"), "vocab_size": text.get("vocab_size"),
        "hidden_size": text.get("hidden_size"), "num_hidden_layers": text.get("num_hidden_layers"),
        "safetensors_shards": shards, "referenced_shards_present": not missing,
    })
for split in ("train", "test"):
    path = root / "data/searchR1_processed_direct" / (split + ".parquet")
    parquet = pq.ParquetFile(path)
    entry = {"dataset": "Search-R1", "split": split, "path": str(path),
             "rows": parquet.metadata.num_rows, "row_groups": parquet.metadata.num_row_groups,
             "schema": str(parquet.schema_arrow), "data_source_counts": {}}
    if "data_source" in parquet.schema_arrow.names:
        counts = pq.read_table(path, columns=["data_source"])["data_source"].value_counts().to_pylist()
        entry["data_source_counts"] = {str(row["values"]): row["counts"] for row in counts}
    report["datasets"].append(entry)
alfworld = root / "data/alfworld/json_2.1.1"
for path in sorted(alfworld.iterdir()):
    if path.is_dir():
        report["datasets"].append({"dataset": "ALFWorld", "split": path.name, "path": str(path),
                                   "game_tw_pddl_count": sum(1 for _ in path.rglob("game.tw-pddl")),
                                   "traj_data_json_count": sum(1 for _ in path.rglob("traj_data.json"))})
report["retrieval"] = {name: {"path": str(root / "data/searchR1" / name),
                              "bytes": (root / "data/searchR1" / name).stat().st_size}
                       for name in ("e5_Flat.index", "corpus_arrow/manifest.json")}
webshop = json.loads((bootstrap / "webshop_report.json").read_text())
report["datasets"].append({"dataset": "WebShop", "profile": "small", **webshop})
report["validation_scope"] = "Copied model configs/shard indices, parquet/ALFWorld metadata and verified WebShop manifest; no GPU or benchmark execution"
target = bootstrap / "data_report.json"
temporary = target.with_suffix(".json.tmp")
temporary.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n")
temporary.replace(target)
print(json.dumps(report, indent=2, ensure_ascii=False))
