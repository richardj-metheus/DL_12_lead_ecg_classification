"""
This is literally a lookup table for models by name for mlflow training and evaluate scripts
"""
from __future__ import annotations

import importlib
import pkgutil

MODEL_REGISTRY: dict = {}


def register(name: str):
    """Decorator to register a model constructor under a string key."""
    def decorator(fn):
        MODEL_REGISTRY[name] = fn
        return fn
    return decorator


def _import_model_modules() -> None:
    """Import all model definition modules so their @register decorators run."""
    package = importlib.import_module("src.models")
    skip_modules = {"__init__", "evaluate", "registry", "train"}

    for module_info in pkgutil.iter_modules(package.__path__):
        if module_info.name in skip_modules:
            continue
        importlib.import_module(f"{package.__name__}.{module_info.name}")


def build_model(name: str, config: dict):
    _import_model_modules()

    if name not in MODEL_REGISTRY:
        raise KeyError(
            f"Unknown model '{name}'. Available: {list(MODEL_REGISTRY.keys())}"
        )
    return MODEL_REGISTRY[name](config)
