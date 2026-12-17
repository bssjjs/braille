"""Model registry: adding a model = one new file in models/zoo + one config block."""

import importlib
import pkgutil

from braille.common.errors import ConfigError
from braille.common.registry import Registry

MODELS: Registry = Registry("模型")


def _discover() -> None:
    from braille.models import zoo

    for mod in pkgutil.iter_modules(zoo.__path__):
        if not mod.name.startswith("_"):
            importlib.import_module(f"{__name__}.zoo.{mod.name}")


def build_model(name: str, config: dict):
    _discover()
    try:
        cls = MODELS.get(name)
    except KeyError as exc:
        raise ConfigError(
            f"模型 {name!r} 未在模型注册表注册；已注册: {', '.join(MODELS.names())}"
        ) from exc
    params = dict(config.get("params") or {})
    try:
        return cls(
            channels=int(config["channels"]),
            input_size=tuple(int(x) for x in config["input_size"]),
            num_classes=int(config["num_classes"]),
            **params,
        )
    except TypeError as exc:
        raise ConfigError(f"模型 {name} 的参数不合法: {exc}") from exc


__all__ = ["MODELS", "build_model"]
