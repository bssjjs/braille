"""Data layouts: how class and split information is organized on disk."""

import importlib
import pkgutil
from dataclasses import dataclass
from pathlib import Path

from braille.common.registry import Registry

LAYOUTS: Registry = Registry("布局")


@dataclass
class LayoutContext:
    dataset_root: Path
    project_root: Path
    output_dir: Path
    channels: int


def _discover() -> None:
    for mod in pkgutil.iter_modules(__path__):
        if mod.name != "__init__" and not mod.name.startswith("_"):
            importlib.import_module(f"{__name__}.{mod.name}")


def get_layout(name: str):
    _discover()
    return LAYOUTS.get(name)


__all__ = ["LAYOUTS", "LayoutContext", "get_layout"]
