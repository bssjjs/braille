import importlib
import pkgutil

from braille.common.registry import Registry

SPLITTERS: Registry = Registry("划分器")


def _discover() -> None:
    for mod in pkgutil.iter_modules(__path__):
        if mod.name != "__init__" and not mod.name.startswith("_"):
            importlib.import_module(f"{__name__}.{mod.name}")


def get_splitter(name: str):
    _discover()
    return SPLITTERS.get(name)


__all__ = ["SPLITTERS", "get_splitter"]
