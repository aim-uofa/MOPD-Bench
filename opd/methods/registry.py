"""Discover method modules and explicit plugins without trainer-side branches."""

from __future__ import annotations

import importlib
import pkgutil
from typing import Mapping

from opd.method_names import canonical_method_name

from .base import DistillationMethod, MethodConfig

_METHODS: dict[str, type[DistillationMethod]] = {}
_DISCOVERED = False


def register_method(name: str):
    def register(cls):
        if not issubclass(cls, DistillationMethod):
            raise TypeError("Registered methods must subclass DistillationMethod")
        if name in _METHODS and _METHODS[name] is not cls:
            raise ValueError(f"Method '{name}' is already registered")
        cls.name = name
        _METHODS[name] = cls
        return cls
    return register


def discover_methods():
    global _DISCOVERED
    if _DISCOVERED:
        return
    package = importlib.import_module(__package__)
    for module in sorted(pkgutil.iter_modules(package.__path__), key=lambda item: item.name):
        if not module.name.startswith("_") and module.name not in {"base", "registry"}:
            importlib.import_module(f"{__package__}.{module.name}")
    _DISCOVERED = True


def load_method_plugin(module_path: str):
    """Import an explicitly requested Python module that registers its methods.

    The runner records this module path in its experiment configuration. Import
    paths, rather than guessed files, preserve normal Python plugin semantics.
    """
    discover_methods()
    return importlib.import_module(module_path)


def list_methods() -> tuple[str, ...]:
    discover_methods()
    return tuple(sorted(_METHODS))


def get_method(name: str, config: MethodConfig | Mapping | None = None) -> DistillationMethod:
    discover_methods()
    name = canonical_method_name(name)
    try:
        cls = _METHODS[name]
    except KeyError:
        raise ValueError(f"Unknown method '{name}'; available: {', '.join(list_methods())}") from None
    return cls(config)
