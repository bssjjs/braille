from pathlib import Path

from braille.common.config import (
    expect_bool,
    expect_choice,
    expect_int,
    expect_keys,
    expect_mapping,
    expect_number,
    fail,
    load_config_file,
)
from braille.common.paths import project_root

TRAIN_TOP_KEYS = {
    "seed",
    "num_workers",
    "device",
    "optimizer",
    "weight_decay",
    "scheduler",
    "label_smoothing",
    "augment",
    "early_stopping",
    "calibration",
}


def load_train_config(path: str | Path | None = None, root: Path | None = None) -> dict:
    root = root or project_root()
    path = Path(path) if path else root / "configs" / "train.yaml"
    data, source, fingerprint = load_config_file(path, root)
    expect_keys(data, TRAIN_TOP_KEYS, TRAIN_TOP_KEYS, source)
    expect_int(data["seed"], source, "seed", min_value=0)
    expect_int(data["num_workers"], source, "num_workers", min_value=0)
    expect_choice(data["device"], {"auto", "cpu", "cuda"}, source, "device")
    expect_choice(data["optimizer"], {"adamw"}, source, "optimizer")
    expect_number(data["weight_decay"], source, "weight_decay", min_value=0)
    expect_choice(data["scheduler"], {"cosine"}, source, "scheduler")
    expect_number(data["label_smoothing"], source, "label_smoothing", min_value=0)
    expect_choice(data["augment"], {"none", "color_jitter"}, source, "augment")
    es = expect_mapping(data["early_stopping"], source, "early_stopping")
    expect_keys(
        es,
        {"monitor", "mode", "patience", "min_delta"},
        {"monitor", "mode", "patience", "min_delta"},
        source,
        "early_stopping",
    )
    expect_choice(es["monitor"], {"val_macro_f1", "val_accuracy"}, source, "early_stopping.monitor")
    expect_choice(es["mode"], {"max", "min"}, source, "early_stopping.mode")
    expect_int(es["patience"], source, "early_stopping.patience", min_value=0)
    expect_number(es["min_delta"], source, "early_stopping.min_delta", min_value=0)
    calib = expect_mapping(data["calibration"], source, "calibration")
    expect_keys(
        calib,
        {"error_cost", "referral_cost"},
        {"error_cost", "referral_cost"},
        source,
        "calibration",
    )
    for key in ("error_cost", "referral_cost"):
        value = expect_number(calib[key], source, f"calibration.{key}", min_value=0)
        if value <= 0:
            fail(source, f"calibration.{key}", "必须大于 0")
    return {"raw": data, "source": source, "fingerprint": fingerprint, "path": path}


def apply_overrides(train: dict, models: dict, overrides: dict | None) -> tuple[dict, dict]:
    """Return copies of train settings and model train hyperparams with CLI overrides applied."""
    t = {
        **train["raw"],
        "early_stopping": dict(train["raw"]["early_stopping"]),
        "calibration": dict(train["raw"]["calibration"]),
    }
    m = dict(models["train"])
    overrides = dict(overrides or {})
    for key in ("epochs", "lr", "batch_size"):
        if key in overrides and overrides[key] is not None:
            m[key] = overrides[key]
    for key in (
        "augment",
        "num_workers",
        "device",
        "seed",
        "optimizer",
        "weight_decay",
        "scheduler",
        "label_smoothing",
    ):
        if key in overrides and overrides[key] is not None:
            t[key] = overrides[key]
    if overrides.get("patience") is not None:
        t["early_stopping"]["patience"] = overrides["patience"]
    t["epochs"] = int(m["epochs"])
    t["lr"] = float(m["lr"])
    t["batch_size"] = int(m["batch_size"])
    if t["epochs"] < 1 or t["batch_size"] < 1 or not t["lr"] > 0:
        fail("命令行", "overrides", "epochs/batch_size 需要正整数，lr 需要正数")
    if t["augment"] not in {"none", "color_jitter"}:
        fail("命令行", "augment", "可选值 ['color_jitter', 'none']")
    if t["device"] not in {"auto", "cpu", "cuda"}:
        fail("命令行", "device", "可选值 ['auto', 'cpu', 'cuda']")
    if int(t["num_workers"]) < 0:
        fail("命令行", "num_workers", "不能为负数")
    return t, m


__all__ = ["apply_overrides", "expect_bool", "load_train_config"]
