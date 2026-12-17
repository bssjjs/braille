import csv

import mlflow
import pytest

from braille.common.errors import TrackingError
from braille.tracking.config import load_tracking_config
from braille.tracking.csv import CsvRecorder
from braille.tracking.mlflow import MLflowRecorder
from braille.tracking.registry import (
    find_run_id,
    promote_alias,
    register_model_version,
    resolve_model_ref,
    search_runs,
)
from braille.tracking.tensorboard import TensorBoardRecorder


def test_csv_and_tensorboard_recorders(tmp_path):
    csv_recorder = CsvRecorder(tmp_path / "run")
    assert csv_recorder.start_run("r1", params={"lr": 0.1}, tags={"run_type": "train"}) == "r1"
    csv_recorder.log_metrics({"loss": 0.5, "acc": 0.9, "text": "ignored"}, step=1)
    csv_recorder.end_run()
    rows = list(csv.reader((tmp_path / "run" / "metrics.csv").open(encoding="utf-8")))
    assert rows[0] == ["step", "metric", "value"]
    assert ["1", "loss", "0.5"] in rows
    assert all(row[1] != "text" for row in rows[1:])

    tb = TensorBoardRecorder(tmp_path / "tb")
    tb.start_run("r1", params={"lr": 0.1}, tags={"run_type": "train"})
    tb.log_metrics({"loss": 0.5, "acc": 0.9}, step=1)
    tb.end_run()
    assert list((tmp_path / "tb").rglob("events.out.tfevents*"))


def test_mlflow_run_registry_alias_and_resolution(tmp_path, workspace_factory):
    workspace = workspace_factory(mlflow=True)
    tracking_cfg = load_tracking_config(root=workspace.root)
    uri = tracking_cfg["raw"]["mlflow"]["tracking_uri"]

    pkg_dir = tmp_path / "package"
    pkg_dir.mkdir()
    (pkg_dir / "meta.yaml").write_text("format_version: 1\n", encoding="utf-8")

    recorder = MLflowRecorder(uri, "tests")
    with pytest.raises(TrackingError):
        recorder.log_metrics({"acc": 0.9})
    run_id = recorder.start_run(
        "run-a",
        params={"dataset": "tiny", "snapshot_fingerprint": "fp-abc"},
        tags={"run_type": "train"},
    )
    recorder.log_metrics({"val_macro_f1": 0.9, "val_accuracy": 0.95}, step=1)
    recorder.log_artifacts(pkg_dir, artifact_path="model_package")
    recorder.end_run()

    runs = search_runs(tracking_cfg, dataset="tiny")
    assert [r["run_id"] for r in runs] == [run_id]
    assert runs[0]["metrics"]["val_macro_f1"] == 0.9
    assert find_run_id(tracking_cfg, "run-a") == run_id
    assert find_run_id(tracking_cfg, run_id) == run_id

    registered = register_model_version(tracking_cfg, dataset="tiny", run_id=run_id)
    assert registered["name"] == "braille-tiny"
    assert int(registered["version"]) == 1
    client = mlflow.MlflowClient(tracking_uri=uri)
    version = client.get_model_version_by_alias("braille-tiny", "challenger")
    assert version.run_id == run_id

    promoted = promote_alias(tracking_cfg, dataset="tiny", run_id=run_id, alias="champion")
    assert promoted["alias"] == "champion"
    champion = client.get_model_version_by_alias("braille-tiny", "champion")
    assert champion.run_id == run_id

    resolved = resolve_model_ref(
        "challenger", tracking_cfg, dataset="tiny", cache_dir=workspace.root / "runs"
    )
    assert (resolved / "meta.yaml").is_file()
    assert resolved.name == "model_package"
