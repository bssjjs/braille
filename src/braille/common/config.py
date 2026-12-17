"""Shared strict-config helpers.

Errors always read: `<file> › <field>: <reason>`.
"""

from pathlib import Path
from typing import Any

from braille.common.errors import ConfigError
from braille.common.paths import display_path


def fail(source: str, field: str, reason: str) -> None:
    shown = field if field else "（根）"
    raise ConfigError(f"{source} › {shown}: {reason}")


def expect_mapping(value: Any, source: str, field: str) -> dict:
    if not isinstance(value, dict):
        fail(source, field, f"需要映射，得到 {type(value).__name__}")
    return value


def expect_keys(
    data: dict,
    allowed: set[str] | tuple[str, ...],
    required: set[str] | tuple[str, ...],
    source: str,
    field: str = "",
) -> None:
    allowed_set = set(allowed)
    missing = [k for k in required if k not in data]
    if missing:
        fail(source, f"{field}.{missing[0]}" if field else missing[0], "缺少必填字段")
    extra = [k for k in data if k not in allowed_set]
    if extra:
        fail(source, f"{field}.{extra[0]}" if field else str(extra[0]), "未知字段")


def expect_type(value: Any, typ: type | tuple[type, ...], source: str, field: str, name: str):
    if isinstance(value, bool) and typ in (int, float, (int, float)):
        fail(source, field, f"需要 {name}，得到 bool")
    if not isinstance(value, typ):
        fail(source, field, f"需要 {name}，得到 {type(value).__name__}")
    return value


def expect_str(value: Any, source: str, field: str) -> str:
    return expect_type(value, str, source, field, "字符串")


def expect_bool(value: Any, source: str, field: str) -> bool:
    return expect_type(value, bool, source, field, "true/false")


def expect_int(value: Any, source: str, field: str, *, min_value: int | None = None) -> int:
    v = expect_type(value, int, source, field, "整数")
    if min_value is not None and v < min_value:
        fail(source, field, f"需要 >= {min_value}，得到 {v}")
    return v


def expect_number(value: Any, source: str, field: str, *, min_value: float | None = None) -> float:
    v = expect_type(value, (int, float), source, field, "数字")
    if min_value is not None and v < min_value:
        fail(source, field, f"需要 >= {min_value}，得到 {v}")
    return float(v)


def expect_list(value: Any, source: str, field: str, *, non_empty: bool = False) -> list:
    v = expect_type(value, list, source, field, "列表")
    if non_empty and not v:
        fail(source, field, "不能为空")
    return v


def expect_choice(value: Any, choices: set | tuple, source: str, field: str):
    if value not in choices:
        fail(source, field, f"可选值 {sorted(choices)}，得到 {value!r}")
    return value


def config_fingerprint(raw: Any) -> str:
    import hashlib
    import json

    payload = json.dumps(raw, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def load_config_file(path: str | Path, root: Path | None = None) -> tuple[dict, str, str]:
    from braille.common.yaml_io import load_yaml

    path = Path(path)
    data = load_yaml(path, root=root)
    source = display_path(path, root)
    if data is None:
        data = {}
    expect_mapping(data, source, "")
    return data, source, config_fingerprint(data)
