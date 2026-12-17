from dataclasses import dataclass
from pathlib import Path

from braille.common.config import (
    config_fingerprint,
    expect_choice,
    expect_int,
    expect_keys,
    expect_list,
    expect_mapping,
    expect_str,
    fail,
)
from braille.common.errors import ConfigError
from braille.common.paths import display_path, project_root, resolve_path
from braille.common.yaml_io import load_yaml


@dataclass
class DatasetConfig:
    name: str
    root: Path  # absolute dataset root
    relative_root: str
    layout: dict
    classes: list[str]
    channels: int
    split: dict
    stats: dict
    checks: list[dict]
    exclude: dict[str, str]
    config_fingerprint: str
    source: str
    raw: dict


def resolve_dataset_config(dataset: str, root: Path | None = None) -> Path:
    root = root or project_root()
    candidate = root / "configs" / "datasets" / f"{dataset}.yaml"
    if candidate.is_file():
        return candidate
    direct = resolve_path(dataset, root)
    if direct.is_file():
        return direct
    return candidate


def load_dataset_config(dataset_or_path: str | Path, root: Path | None = None) -> DatasetConfig:
    root = root or project_root()
    path = resolve_dataset_config(str(dataset_or_path), root)
    if not path.is_file():
        raise ConfigError(f"{display_path(path, root)}: 数据集配置不存在")
    data = load_yaml(path, root=root)
    source = display_path(path, root)
    data = expect_mapping(data, source, "")
    expect_keys(
        data,
        {"name", "root", "layout", "classes", "channels", "split", "stats", "checks", "exclude"},
        {"name", "root", "layout", "classes", "channels", "split", "stats", "checks"},
        source,
    )
    if not data.get("exclude"):
        data["exclude"] = {}
    name = expect_str(data["name"], source, "name")
    relative_root = expect_str(data["root"], source, "root")
    layout = expect_mapping(data["layout"], source, "layout")
    expect_str(layout.get("method", ""), source, "layout.method")
    expect_keys(
        layout,
        {"method", *({"splits", "separator", "image_exts"} & layout.keys())},
        {"method"},
        source,
        "layout",
    )
    if layout["method"] == "csv_boxes":
        expect_keys(layout, {"method", "splits"}, {"method", "splits"}, source, "layout")
        expect_mapping(layout["splits"], source, "layout.splits")
    classes = expect_list(data["classes"], source, "classes", non_empty=True)
    for i, c in enumerate(classes):
        expect_str(c, source, f"classes[{i}]")
    if len(set(classes)) != len(classes):
        fail(source, "classes", "类名不能重复")
    channels = expect_choice(data["channels"], {1, 3}, source, "channels")
    split = expect_mapping(data["split"], source, "split")
    expect_str(split.get("method", ""), source, "split.method")
    stats = expect_mapping(data["stats"], source, "stats")
    expect_keys(stats, {"size"}, {"size"}, source, "stats")
    size = expect_list(stats["size"], source, "stats.size")
    if len(size) != 2:
        fail(source, "stats.size", "需要 [高, 宽] 两个整数")
    expect_int(size[0], source, "stats.size[0]", min_value=1)
    expect_int(size[1], source, "stats.size[1]", min_value=1)
    checks = expect_list(data["checks"], source, "checks")
    parsed_checks = []
    for i, item in enumerate(checks):
        item = expect_mapping(item, source, f"checks[{i}]")
        expect_keys(item, {"name", "params"}, {"name"}, source, f"checks[{i}]")
        cname = expect_str(item["name"], source, f"checks[{i}].name")
        params = item.get("params") or {}
        expect_mapping(params, source, f"checks[{i}].params")
        parsed_checks.append({"name": cname, "params": params})
    exclude = expect_mapping(data.get("exclude") or {}, source, "exclude")
    for k, v in exclude.items():
        expect_str(k, source, "exclude")
        expect_str(v, source, f"exclude[{k}]")
    absolute_root = resolve_path(relative_root, root)
    return DatasetConfig(
        name=name,
        root=absolute_root,
        relative_root=relative_root,
        layout=layout,
        classes=list(classes),
        channels=channels,
        split=split,
        stats=stats,
        checks=parsed_checks,
        exclude=dict(exclude),
        config_fingerprint=config_fingerprint(data),
        source=source,
        raw=data,
    )
