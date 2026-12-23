"""Independent OPD objectives with automatically discovered implementations."""

from .base import DistillationBatch, DistillationMethod, LossOutput, MethodConfig
from .registry import get_method, list_methods, load_method_plugin, register_method

__all__ = [
    "DistillationBatch", "DistillationMethod", "LossOutput", "MethodConfig",
    "get_method", "list_methods", "load_method_plugin", "register_method",
]
