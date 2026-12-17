import json
from pathlib import Path

from braille.tracking.base import Recorder


class TensorBoardRecorder(Recorder):
    """TensorBoard scalar writer; multiple runs under one log root overlap in the UI."""

    def __init__(self, log_dir: Path):
        self.log_dir = Path(log_dir)
        self.writer = None
        self.run_id = None

    def start_run(self, run_name: str, params: dict | None = None, tags: dict | None = None):
        from torch.utils.tensorboard import SummaryWriter

        self.log_dir.mkdir(parents=True, exist_ok=True)
        self.writer = SummaryWriter(log_dir=str(self.log_dir / run_name))
        self.run_id = run_name
        if tags:
            self.writer.add_text("run/tags", json.dumps(tags, ensure_ascii=False))
        if params:
            self.writer.add_text("run/params", json.dumps(params, ensure_ascii=False))
        return run_name

    def log_params(self, params: dict):
        if self.writer is None:
            raise RuntimeError("log_params 前需要 start_run")
        self.writer.add_text("run/params", json.dumps(params, ensure_ascii=False))

    def log_metrics(self, metrics: dict, step: int | None = None):
        if self.writer is None:
            raise RuntimeError("log_metrics 前需要 start_run")
        for key in sorted(metrics):
            value = metrics[key]
            if isinstance(value, (int, float)) and not isinstance(value, bool):
                self.writer.add_scalar(key, float(value), step or 0)
        self.writer.flush()

    def log_artifact(self, path: str | Path, artifact_path: str | None = None):
        del path, artifact_path

    def log_artifacts(self, directory: str | Path, artifact_path: str | None = None):
        del directory, artifact_path

    def set_tags(self, tags: dict):
        if self.writer is not None:
            self.writer.add_text("run/tags", json.dumps(tags, ensure_ascii=False))

    def end_run(self, status: str = "FINISHED"):
        if self.writer is not None:
            self.writer.add_text("run/status", status)
            self.writer.close()
            self.writer = None
