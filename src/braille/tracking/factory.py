from pathlib import Path

from braille.tracking.base import Recorder
from braille.tracking.composite import CompositeRecorder
from braille.tracking.csv import CsvRecorder
from braille.tracking.mlflow import MLflowRecorder
from braille.tracking.tensorboard import TensorBoardRecorder


def build_recorders(tracking_cfg: dict, run_dir: Path) -> CompositeRecorder:
    raw = tracking_cfg["raw"]
    recorders: list[Recorder] = []
    if raw["csv"]:
        recorders.append(CsvRecorder(run_dir))
    if raw["tensorboard"]:
        recorders.append(TensorBoardRecorder(run_dir / "tensorboard"))
    if raw["mlflow"]["enabled"]:
        recorders.append(
            MLflowRecorder(
                tracking_uri=raw["mlflow"]["tracking_uri"],
                experiment=raw["mlflow"]["experiment"],
            )
        )
    return CompositeRecorder(recorders)
