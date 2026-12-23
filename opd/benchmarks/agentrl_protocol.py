"""Task identities and metrics aligned with Self-Distillation-AgentRL."""

from collections import Counter
import hashlib
import json
from pathlib import Path

import numpy as np

from .catalog import AGENTRL_COMMIT


SEARCH_SOURCES = ("nq", "triviaqa", "popqa", "hotpotqa", "2wikimultihopqa", "musique", "bamboogle")
SEARCH_EVAL_COUNTS = {name: 125 if name == "bamboogle" else 500 for name in SEARCH_SOURCES}
ALFWORLD_TASKS = {
    "pick_and_place_simple": "Pick", "look_at_obj_in_light": "Look",
    "pick_clean_then_place_in_recep": "Clean", "pick_heat_then_place_in_recep": "Heat",
    "pick_cool_then_place_in_recep": "Cool", "pick_two_obj_and_place": "Pick2",
}


def search_eval_indices(sources):
    """Match upstream prepare_search_eval_subset.py, including RNG restart per source."""
    sources = np.asarray(sources, dtype=object)
    if set(sources) != set(SEARCH_SOURCES):
        raise ValueError("Search-QA evaluation requires exactly the seven published sources")
    indices = []
    for source in SEARCH_SOURCES:
        pool = np.flatnonzero(sources == source)
        required = SEARCH_EVAL_COUNTS[source]
        if len(pool) < required:
            raise ValueError(f"Not enough {source} evaluation questions: {len(pool)} < {required}")
        if len(pool) > 500:
            pool = np.random.RandomState(0).permutation(pool)[:500]
        indices.extend(pool.tolist())
    return np.asarray(sorted(indices), dtype=np.int64)


def prepare_search_eval(root):
    import pyarrow as pa
    import pyarrow.parquet as pq

    root = Path(root)
    source = root / "data/searchR1_processed_direct/test.parquet"
    target = root / "data/mopd/eval/searchqa.parquet"
    manifest_path = target.with_suffix(".manifest.json")
    digest = hashlib.sha256(source.read_bytes()).hexdigest()
    if target.exists() and manifest_path.exists():
        metadata = json.loads(manifest_path.read_text())
        if metadata.get("source_sha256") == digest and metadata.get("protocol_commit") == AGENTRL_COMMIT:
            if hashlib.sha256(target.read_bytes()).hexdigest() == metadata.get("parquet_sha256"):
                return target
    table = pq.read_table(source)
    indices = search_eval_indices(table["data_source"].to_pylist())
    selected = table.take(pa.array(indices))
    counts = dict(Counter(selected["data_source"].to_pylist()))
    if counts != SEARCH_EVAL_COUNTS:
        raise ValueError(f"Search-QA evaluation split mismatch: {counts}")
    target.parent.mkdir(parents=True, exist_ok=True)
    from .datasets import atomic_output
    with atomic_output(target) as temporary:
        pq.write_table(selected, temporary)
    with atomic_output(manifest_path) as temporary:
        temporary.write_text(json.dumps({"protocol_commit": AGENTRL_COMMIT,
            "source_sha256": digest, "source_row_indices": indices.tolist(),
            "counts": counts, "rows": len(selected),
            "parquet_sha256": hashlib.sha256(target.read_bytes()).hexdigest()}, indent=2) + "\n")
    return target


def alfworld_category(gamefile):
    for component in Path(str(gamefile)).parts:
        for name, label in ALFWORLD_TASKS.items():
            if component == name or component.startswith(name + "-"):
                return label
    raise ValueError(f"Cannot identify ALFWorld task category from {gamefile!r}")
