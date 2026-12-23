"""Real SDAR benchmark adapters, independent of the distillation method."""

from .config import build_benchmark_config, canonicalize_benchmark
from .assets import prepare_benchmark_data, validate_benchmark_assets

__all__ = [
    "build_benchmark_config", "canonicalize_benchmark", "prepare_benchmark_data",
    "validate_benchmark_assets", "check_retriever", "retriever_command",
]


def __getattr__(name):
    # Keep `python -m opd.benchmarks.retrieval` free of eager module execution.
    if name in {"check_retriever", "retriever_command"}:
        from importlib import import_module
        return getattr(import_module(".retrieval", __name__), name)
    raise AttributeError(name)
