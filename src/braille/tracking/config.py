from pathlib import Path

from braille.common.config import (
    expect_bool,
    expect_choice,
    expect_keys,
    expect_mapping,
    expect_str,
    load_config_file,
)
from braille.common.paths import project_root


def load_tracking_config(path: str | Path | None = None, root: Path | None = None) -> dict:
    root = root or project_root()
    path = Path(path) if path else root / "configs" / "tracking.yaml"
    data, source, fingerprint = load_config_file(path, root)
    expect_keys(
        data,
        {"mlflow", "tensorboard", "csv", "git_dirty"},
        {"mlflow", "tensorboard", "csv", "git_dirty"},
        source,
    )
    mlflow = expect_mapping(data["mlflow"], source, "mlflow")
    expect_keys(
        mlflow,
        {"enabled", "tracking_uri", "experiment", "model_name_prefix", "alias"},
        {"enabled", "tracking_uri", "experiment", "model_name_prefix", "alias"},
        source,
        "mlflow",
    )
    expect_bool(mlflow["enabled"], source, "mlflow.enabled")
    for key in ("tracking_uri", "experiment", "model_name_prefix", "alias"):
        expect_str(mlflow[key], source, f"mlflow.{key}")
    expect_bool(data["tensorboard"], source, "tensorboard")
    expect_bool(data["csv"], source, "csv")
    expect_choice(data["git_dirty"], {"warn", "refuse"}, source, "git_dirty")
    return {"raw": data, "source": source, "fingerprint": fingerprint}
