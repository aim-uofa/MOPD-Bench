"""Episode-weighted evaluation with exact accounting across variable batch sizes.

The collector must preserve ``episode_success``, WebShop ``episode_task_score``,
``dataset_index`` and ``episode_valid`` on every generated turn. Legacy
broadcast batch means are intentionally not treated as per-episode labels.
"""

from collections import defaultdict
import math

from .config import canonicalize_benchmark, SEARCH_TEST_SOURCES

_SUM_FIELDS = ("episodes", "turns", "success_sum", "reward_sum", "length_sum",
               "tool_calls_sum", "task_score_sum", "task_score_count")


def _number(value, name):
    if hasattr(value, "item"):
        value = value.item()
    value = float(value)
    if not math.isfinite(value):
        raise ValueError(f"Nonfinite evaluation value in {name}: {value}")
    return value


def _metrics(totals, benchmark):
    count = int(totals["episodes"])
    result = {"episodes": count, "turns": int(totals["turns"])}
    if not count:
        return result
    result.update({
        "success_rate": totals["success_sum"] / count,
        "episode_rewards/mean": totals["reward_sum"] / count,
        "episode_lengths/mean": totals["length_sum"] / count,
        "tool_callings/mean": totals["tool_calls_sum"] / count,
    })
    if totals["task_score_count"]:
        result["task_score"] = totals["task_score_sum"] / totals["task_score_count"]
    if benchmark == "searchqa":
        result["em"] = result["success_rate"]
    return result


def _public_summary(totals, by_source, benchmark, categories=None):
    result = _metrics(totals, benchmark)
    result["benchmark"] = benchmark
    result["sources"] = {source: _metrics(values, benchmark) for source, values in sorted(by_source.items())}
    result["sources_evaluated"] = len(by_source)
    if benchmark == "alfworld":
        result["categories"] = {key: _metrics(value, benchmark) for key, value in (categories or {}).items()}
    if benchmark == "searchqa" and totals["episodes"]:
        result["em_micro"] = result["em"]
        result["em_macro"] = sum(values["em"] for values in result["sources"].values()) / len(by_source)
    return result


def summarize_batch(batch, benchmark=None) -> dict:
    """Deduplicate turns by traj_uid, drop invalid padded episodes, and sum stats.

    Input is a verl DataProto or any object with ``non_tensor_batch`` arrays.
    A false ``episode_valid`` or a negative ``dataset_index`` excludes an
    entire episode. The returned ``_totals``, ``_sources`` and ``_task_keys``
    are internal aggregation state; ``aggregate_summaries`` strips them from
    its JSON-ready output. No averaging over generated turns is performed.
    """
    data = batch.non_tensor_batch
    if "traj_uid" not in data:
        raise ValueError("Evaluation batch must contain traj_uid")
    size = len(data["traj_uid"])
    if benchmark is not None:
        benchmark = canonicalize_benchmark(benchmark)
    else:
        sources = {str(value) for value in data.get("data_source", [])}
        if sources and sources <= set(SEARCH_TEST_SOURCES):
            benchmark = "searchqa"
        elif sources == {"webshop"}:
            benchmark = "webshop"
        elif sources == {"alfworld"}:
            benchmark = "alfworld"
    for key, values in data.items():
        if len(values) != size:
            raise ValueError(f"Evaluation metadata length mismatch: {key}")

    grouped = defaultdict(list)
    for index, uid in enumerate(data["traj_uid"]):
        grouped[str(uid)].append(index)
    totals = {key: 0 for key in _SUM_FIELDS}
    by_source = {}
    categories = {}
    task_keys = []
    excluded = 0
    valid_column = data.get("episode_valid")
    index_column = data.get("dataset_index")
    active_column = data.get("active_masks")
    source_column = data.get("data_source")
    for uid, indices in grouped.items():
        first = indices[0]
        valid = [(valid_column is None or bool(valid_column[i])) and
                 (index_column is None or int(index_column[i]) >= 0) for i in indices]
        if len(set(valid)) != 1:
            raise ValueError(f"Inconsistent episode_valid metadata within trajectory {uid}")
        if not valid[0]:
            excluded += 1
            continue
        active = [i for i in indices if active_column is None or bool(active_column[i])]
        if not active:
            continue
        first = active[0]
        source_values = {str(source_column[i]) if source_column is not None else "unknown" for i in active}
        if len(source_values) != 1:
            raise ValueError(f"A trajectory has multiple data_source values: {uid}")
        source = source_values.pop()

        def episode_value(key, default=None):
            if key not in data:
                if default is None:
                    raise ValueError(f"Collector did not preserve required episode metadata: {key}")
                return default
            values = [_number(data[key][i], key) for i in active]
            if any(value != values[0] for value in values[1:]):
                raise ValueError(f"Episode-level {key} changes across turns in trajectory {uid}")
            return values[0]

        reward = episode_value("episode_rewards")
        threshold = 10.0 if benchmark in {"alfworld", "webshop"} else 1.0
        success = episode_value("episode_success", float(reward >= threshold))
        if not 0 <= success <= 1:
            raise ValueError(f"episode_success must be in [0,1], got {success}")
        task_score = None
        if "episode_task_score" in data:
            task_score = episode_value("episode_task_score")
            if not 0 <= task_score <= 1:
                raise ValueError(f"WebShop task_score must be in [0,1], got {task_score}")
        elif benchmark == "webshop":
            raise ValueError("WebShop episode_task_score is missing; preserve each episode's score in the collector, not a broadcast batch mean")
        stats = {
            "episodes": 1, "turns": len(active), "success_sum": success,
            "reward_sum": reward, "length_sum": episode_value("episode_lengths", float(len(active))),
            "tool_calls_sum": episode_value("tool_callings", 0.0),
            "task_score_sum": task_score or 0.0, "task_score_count": int(task_score is not None),
        }
        source_totals = by_source.setdefault(source, {key: 0 for key in _SUM_FIELDS})
        for key, value in stats.items():
            totals[key] += value
            source_totals[key] += value
        if benchmark == "alfworld" and data.get("gamefile") is not None:
            from .agentrl_protocol import alfworld_category
            try:
                category = alfworld_category(data["gamefile"][first])
            except ValueError:
                category = "unknown"
            category_totals = categories.setdefault(category, {key: 0 for key in _SUM_FIELDS})
            for key, value in stats.items():
                category_totals[key] += value
        if "gamefile" in data and data["gamefile"][first]:
            identity = "gamefile:" + str(data["gamefile"][first])
        elif "task_id" in data and data["task_id"][first]:
            identity = "task:" + str(data["task_id"][first])
        elif "dataset_index" in data:
            identity = f"row:{source}:{int(data['dataset_index'][first])}"
        else:
            identity = "trajectory:" + uid
        task_keys.append(identity)
    result = _public_summary(totals, by_source, benchmark, categories)
    result.update({"excluded_episodes": excluded, "_totals": totals,
                   "_sources": by_source, "_task_keys": task_keys, "_categories": categories})
    return result


def aggregate_summaries(
    summaries, *, expected_episodes=None, expected_source_counts=None,
    require_unique_tasks=True,
) -> dict:
    """Merge sufficient statistics, not means; optionally enforce full coverage.

    For the AgentRL Search-QA protocol pass expected_episodes=3125 and
    expected_source_counts=SEARCH_EVAL_COUNTS. Set require_unique_tasks=False
    only for an explicitly declared repeated-sampling evaluation.
    """
    totals = {key: 0 for key in _SUM_FIELDS}
    by_source = {}
    categories = {}
    seen = set()
    benchmark = None
    excluded = 0
    batches = 0
    for summary in summaries:
        current_benchmark = summary.get("benchmark")
        if batches and current_benchmark != benchmark:
            raise ValueError("Cannot aggregate different benchmarks together")
        benchmark = current_benchmark
        batches += 1
        excluded += summary.get("excluded_episodes", 0)
        for identity in summary["_task_keys"]:
            if require_unique_tasks and identity in seen:
                raise ValueError(f"Evaluation repeated a task: {identity}")
            seen.add(identity)
        for key in _SUM_FIELDS:
            totals[key] += summary["_totals"][key]
        for source, stats in summary["_sources"].items():
            source_totals = by_source.setdefault(source, {key: 0 for key in _SUM_FIELDS})
            for key in _SUM_FIELDS:
                source_totals[key] += stats[key]
        for category, stats in summary.get("_categories", {}).items():
            category_totals = categories.setdefault(category, {key: 0 for key in _SUM_FIELDS})
            for key in _SUM_FIELDS:
                category_totals[key] += stats[key]
    if expected_episodes is not None and totals["episodes"] != expected_episodes:
        raise ValueError(f"Incomplete evaluation: expected {expected_episodes} episodes, got {totals['episodes']}")
    if expected_source_counts is not None:
        actual = {source: int(stats["episodes"]) for source, stats in by_source.items()}
        if actual != dict(expected_source_counts):
            raise ValueError(f"Evaluation source coverage mismatch: expected {expected_source_counts}, got {actual}")
    result = _public_summary(totals, by_source, benchmark, categories)
    result.update({"batches": batches, "excluded_episodes": excluded,
                   "unique_task_ids": len(seen),
                   "coverage_checked": expected_episodes is not None or expected_source_counts is not None})
    return result
