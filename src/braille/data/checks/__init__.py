import importlib
import pkgutil

from braille.common.errors import ConfigError
from braille.common.registry import Registry
from braille.data.checks.base import CheckContext, CheckReport, finding, worst

CHECKS: Registry = Registry("检查")


def _discover() -> None:
    for mod in pkgutil.iter_modules(__path__):
        if mod.name not in ("__init__", "base") and not mod.name.startswith("_"):
            importlib.import_module(f"{__name__}.{mod.name}")


def run_checks(frame, check_configs: list[dict], ctx: CheckContext) -> list[CheckReport]:
    _discover()
    reports = []
    for item in check_configs:
        name = item["name"]
        try:
            fn = CHECKS.get(name)
        except KeyError as exc:
            raise ConfigError(f"{ctx.source} › checks: 未知检查 {name!r}") from exc
        try:
            report = fn(frame, item.get("params") or {}, ctx)
        except ConfigError:
            raise
        except Exception as exc:  # noqa: BLE001
            raise ConfigError(f"{ctx.source} › checks.{name}: 执行失败: {exc}") from exc
        reports.append(report)
    return reports


__all__ = ["CHECKS", "CheckContext", "CheckReport", "finding", "run_checks", "worst"]
