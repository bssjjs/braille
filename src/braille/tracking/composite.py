from pathlib import Path

from braille.tracking.base import Recorder


class CompositeRecorder(Recorder):
    """Fan out one recording call to several backends."""

    def __init__(self, recorders: list[Recorder]):
        self.recorders = list(recorders)
        self.run_id = None
        self._started = False

    def start_run(self, run_name: str, params: dict | None = None, tags: dict | None = None):
        for rec in self.recorders:
            rec.start_run(run_name, params=params, tags=tags)
        self._started = True
        for rec in self.recorders:
            if rec.run_id:
                self.run_id = rec.run_id
                break
        return self.run_id

    def log_params(self, params: dict):
        for rec in self.recorders:
            rec.log_params(params)

    def log_metrics(self, metrics: dict, step: int | None = None):
        for rec in self.recorders:
            rec.log_metrics(metrics, step=step)

    def log_artifact(self, path: str | Path, artifact_path: str | None = None):
        for rec in self.recorders:
            rec.log_artifact(path, artifact_path=artifact_path)

    def log_artifacts(self, directory: str | Path, artifact_path: str | None = None):
        for rec in self.recorders:
            rec.log_artifacts(directory, artifact_path=artifact_path)

    def set_tags(self, tags: dict):
        for rec in self.recorders:
            rec.set_tags(tags)

    def end_run(self, status: str = "FINISHED"):
        if not self._started:
            return
        errors = []
        for rec in self.recorders:
            try:
                rec.end_run(status)
            except Exception as exc:  # noqa: BLE001
                errors.append(f"{type(rec).__name__}: {exc}")
        self._started = False
        if errors:
            raise RuntimeError("关闭记录后端失败: " + "; ".join(errors))
