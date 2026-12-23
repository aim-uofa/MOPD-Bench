"""Explicit domain, dataset, and evaluation identities for six-domain MOPD."""

from dataclasses import dataclass


DOMAINS = ("math", "code", "instruction_following", "alfworld", "webshop", "searchqa")
# Default output budget for code-domain training rollouts.
CODE_RESPONSE_LENGTH = 16384
DOMAIN_ALIASES = {
    "if": "instruction_following", "instruction": "instruction_following",
    "instructionfollowing": "instruction_following", "instructfollowing": "instruction_following",
    "search": "searchqa", "searchr1": "searchqa",
}
DOMAIN_BENCHMARKS = {
    "math": ("gsm8k", "math500", "aime24", "aime25", "hmmt25"),
    "code": ("humaneval_plus", "mbpp_plus", "livecodebench_v5", "livecodebench_v6"),
    "instruction_following": ("ifeval", "ifbench"),
    "alfworld": ("alfworld",), "webshop": ("webshop",), "searchqa": ("searchqa",),
}
BENCHMARK_ALIASES = {
    "humaneval+": "humaneval_plus", "humanevalplus": "humaneval_plus",
    "mbpp+": "mbpp_plus", "mbppplus": "mbpp_plus", "math-500": "math500",
    "aime2024": "aime24", "aime2025": "aime25", "hmmt2025": "hmmt25",
    "lcb_v5": "livecodebench_v5", "lcb_v6": "livecodebench_v6",
}


def canonical_domain(value):
    key = value.strip().lower().replace("-", "_").replace(" ", "_")
    key = DOMAIN_ALIASES.get(key, DOMAIN_ALIASES.get(key.replace("_", ""), key))
    if key not in DOMAINS:
        raise ValueError(f"Unknown domain {value!r}; choose {', '.join(DOMAINS)}")
    return key


def expand_benchmarks(values):
    """Expand domain names without losing the user's order or duplicating tasks."""
    if isinstance(values, str):
        values = values.split(",")
    known = {b for names in DOMAIN_BENCHMARKS.values() for b in names}
    result = []
    for value in values:
        key = value.strip().lower().replace(" ", "_")
        key = BENCHMARK_ALIASES.get(key, key)
        if key == "all":
            names = [b for d in DOMAINS for b in DOMAIN_BENCHMARKS[d]]
        elif key in known:
            names = [key]
        else:
            names = DOMAIN_BENCHMARKS[canonical_domain(key)]
        for name in names:
            if name not in result:
                result.append(name)
    if not result:
        raise ValueError("At least one evaluation benchmark is required")
    return result


def benchmark_domain(name):
    for domain, benchmarks in DOMAIN_BENCHMARKS.items():
        if name in benchmarks:
            return domain
    raise ValueError(f"Unknown evaluation benchmark: {name}")


@dataclass(frozen=True)
class DatasetSource:
    repository: str
    split: str
    subset: str | None = None
    expected_rows: int | None = None


# Split names are explicit: several evaluation-only datasets call their split
# "train". They are never included in a domain's training prompt pool.
HF_SOURCES = {
    "instruction_following_train": DatasetSource("allenai/IF_multi_constraints_upto5", "train"),
    "gsm8k": DatasetSource("openai/gsm8k", "test", "main", 1319),
    "math500": DatasetSource("HuggingFaceH4/MATH-500", "test", expected_rows=500),
    "aime24": DatasetSource("HuggingFaceH4/aime_2024", "train", expected_rows=30),
    "aime25": DatasetSource("math-ai/aime25", "test", expected_rows=30),
    "hmmt25": DatasetSource("MathArena/hmmt_feb_2025", "train", expected_rows=30),
    "ifeval": DatasetSource("google/IFEval", "train", expected_rows=541),
    "ifbench": DatasetSource("allenai/IFBench_test", "train", expected_rows=300),
}
DAPO_URL = "https://raw.githubusercontent.com/Thinking-Space/Rethinking-OPD/ac26e38d6f1572eb027597b48a9f4e01f6915ef8/datasets/dapo-math-17k-processed.parquet"
ACECODE_URL = "https://drive.google.com/file/d/1eyxdcLRiEI0Km9ohaGxah0hj53iUWuMA/view"
AGENTRL_COMMIT = "35a44f5c5647b1785ad23ddf0ffbd196b695bf86"
AGENTRL_REPOSITORY = "https://github.com/aim-uofa/Self-Distillation-AgentRL"
