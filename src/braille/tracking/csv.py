import csv
from pathlib import Path

from braille.tracking.base import Recorder


class CsvRecorder(Recorder):
    """Writes every metric point to <run_dir>/metrics.csv (step,metric,value)."""

    def __init__(self, run_dir: Path):
        self.run_dir = Path(run_dir)
        self.path = self.run_dir / "metrics.csv"
        self._file = None
        self._writer = None
        self.run_id = None

    def start_run(self, run_name: str, params: dict | None = None, tags: dict | None = None):
        del params, tags
        self.run_dir.mkdir(parents=True, exist_ok=True)
        self._file = open(self.path, "w", encoding="utf-8", newline="")
        self._writer = csv.writer(self._file, lineterminator="\n")
        self._writer.writerow(["step", "metric", "value"])
        self.run_id = run_name
        return run_name

    def log_params(self, params: dict):
        del params

    def log_metrics(self, metrics: dict, step: int | None = None):
        if self._writer is None:
            raise RuntimeError("log_metrics 前需要 start_run")
        for key in sorted(metrics):
            value = metrics[key]
            if isinstance(value, (int, float)) and not isinstance(value, bool):
                self._writer.writerow(["" if step is None else step, key, value])
        if self._file:
            self._file.flush()

    def log_artifact(self, path: str | Path, artifact_path: str | None = None):
        del path, artifact_path

    def log_artifacts(self, directory: str | Path, artifact_path: str | None = None):
        del directory, artifact_path

    def set_tags(self, tags: dict):
        del tags

    def end_run(self, status: str = "FINISHED"):
        del status
        if self._file:
            self._file.close()
            self._file = None
            self._writer = None
