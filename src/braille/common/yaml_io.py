from pathlib import Path
from typing import Any

import yaml

from braille.common.errors import ConfigError
from braille.common.paths import display_path


class StrictLoader(yaml.SafeLoader):
    """YAML loader: duplicate keys rejected, yes/no not read as booleans."""


# Rebuild implicit resolvers: drop YAML 1.1 bool and timestamp surprises.
StrictLoader.yaml_implicit_resolvers = {}
for _ch, _resolvers in yaml.SafeLoader.yaml_implicit_resolvers.items():
    StrictLoader.yaml_implicit_resolvers[_ch] = [
        r
        for r in _resolvers
        if r[0] not in ("tag:yaml.org,2002:bool", "tag:yaml.org,2002:timestamp")
    ]
StrictLoader.add_implicit_resolver(
    "tag:yaml.org,2002:bool",
    __import__("re").compile(r"^(?:true|True|TRUE|false|False|FALSE)$"),
    list("tTfF"),
)


def _construct_mapping(loader: StrictLoader, node: yaml.MappingNode, deep: bool = False):
    mapping = {}
    for key_node, value_node in node.value:
        key = loader.construct_object(key_node, deep=deep)
        if key in mapping:
            raise ConfigError(f"line {key_node.start_mark.line + 1}: 重复键 {key!r}")
        mapping[key] = loader.construct_object(value_node, deep=deep)
    return mapping


StrictLoader.add_constructor(
    yaml.resolver.BaseResolver.DEFAULT_MAPPING_TAG,
    lambda loader, node: _construct_mapping(loader, node),
)


def load_yaml(path: Path, *, root: Path | None = None) -> Any:
    path = Path(path)
    if not path.is_file():
        raise ConfigError(f"{display_path(path, root)}: 文件不存在")
    try:
        text = path.read_text(encoding="utf-8")
    except UnicodeDecodeError as exc:
        raise ConfigError(f"{display_path(path, root)} › 编码: 需要 UTF-8（{exc}）") from exc
    try:
        return yaml.load(text, Loader=StrictLoader)  # noqa: S506 - custom SafeLoader subclass
    except ConfigError as exc:
        raise ConfigError(f"{display_path(path, root)} › {exc}") from exc
    except yaml.YAMLError as exc:
        mark = getattr(exc, "problem_mark", None)
        where = f"line {mark.line + 1}" if mark else "语法"
        problem = getattr(exc, "problem", str(exc))
        raise ConfigError(f"{display_path(path, root)} › {where}: {problem}") from exc


def dump_yaml(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        yaml.safe_dump(data, allow_unicode=True, sort_keys=False), encoding="utf-8", newline="\n"
    )
