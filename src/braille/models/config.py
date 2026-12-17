from pathlib import Path

from braille.common.config import (
    expect_bool,
    expect_choice,
    expect_int,
    expect_keys,
    expect_list,
    expect_mapping,
    expect_number,
    fail,
    load_config_file,
)
from braille.common.errors import ConfigError
from braille.common.paths import display_path, project_root

MODEL_KEYS = {"enabled", "input_size", "channels", "normalization", "params", "train"}
TRAIN_KEYS = {"lr", "batch_size", "epochs"}


def load_models_config(path: str | Path | None = None, root: Path | None = None) -> dict:
    root = root or project_root()
    path = Path(path) if path else root / "configs" / "models.yaml"
    data, source, fingerprint = load_config_file(path, root)
    expect_keys(data, {"models"}, {"models"}, source)
    models = expect_mapping(data["models"], source, "models")
    if not models:
        fail(source, "models", "至少需要一个模型")
    names = {m.name for m in []}
    for name, entry in models.items():
        field = f"models.{name}"
        entry = expect_mapping(entry, source, field)
        expect_keys(entry, MODEL_KEYS, MODEL_KEYS, source, field)
        expect_bool(entry["enabled"], source, f"{field}.enabled")
        size = expect_list(entry["input_size"], source, f"{field}.input_size")
        if len(size) != 2:
            fail(source, f"{field}.input_size", "需要 [高, 宽] 两个正整数")
        expect_int(size[0], source, f"{field}.input_size[0]", min_value=1)
        expect_int(size[1], source, f"{field}.input_size[1]", min_value=1)
        expect_choice(entry["channels"], {1, 3}, source, f"{field}.channels")
        expect_choice(
            entry["normalization"], {"dataset", "imagenet"}, source, f"{field}.normalization"
        )
        expect_mapping(entry["params"], source, f"{field}.params")
        train = expect_mapping(entry["train"], source, f"{field}.train")
        expect_keys(train, TRAIN_KEYS, TRAIN_KEYS, source, f"{field}.train")
        expect_number(train["lr"], source, f"{field}.train.lr", min_value=1e-9)
        expect_int(train["batch_size"], source, f"{field}.train.batch_size", min_value=1)
        expect_int(train["epochs"], source, f"{field}.train.epochs", min_value=1)
    del names
    return {"models": models, "source": source, "fingerprint": fingerprint, "path": path}


def get_model_entry(config: dict, name: str, *, require_enabled: bool = True) -> dict:
    models = config["models"]
    if name not in models:
        raise ConfigError(f"{config['source']} › models.{name}: 模型不在清单中")
    entry = models[name]
    if require_enabled and not entry["enabled"]:
        raise ConfigError(f"{config['source']} › models.{name}.enabled: 模型已停用")
    return entry


def resolve_model_config(config: dict, name: str, num_classes: int) -> dict:
    entry = get_model_entry(config, name)
    return {
        "channels": int(entry["channels"]),
        "input_size": [int(x) for x in entry["input_size"]],
        "num_classes": int(num_classes),
        "normalization": entry["normalization"],
        "params": dict(entry["params"]),
    }


def model_training_hparams(config: dict, name: str) -> dict:
    entry = get_model_entry(config, name)
    return {
        "lr": float(entry["train"]["lr"]),
        "batch_size": int(entry["train"]["batch_size"]),
        "epochs": int(entry["train"]["epochs"]),
    }


def enabled_model_names(config: dict) -> list[str]:
    return [name for name, entry in config["models"].items() if entry["enabled"]]


__all__ = [
    "display_path",
    "get_model_entry",
    "load_models_config",
    "model_training_hparams",
    "resolve_model_config",
]
