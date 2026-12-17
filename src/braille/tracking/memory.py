from pathlib import Path

from braille.tracking.base import Recorder


class MemoryRecorder(Recorder):
    """In-memory implementation used by tests and dry runs."""

    def __init__(self):
        self.run_id = None
        self.runs: list[dict] = []
        self._current: dict | None = None

    def start_run(self, run_name: str, params: dict | None = None, tags: dict | None = None):
        self.run_id = f"memory-{len(self.runs) + 1}"
        self._current = {
            "run_id": self.run_id,
            "run_name": run_name,
            "params": {},
            "metrics": [],
            "artifacts": [],
            "tags": {},
            "status": "RUNNING",
        }
        self.runs.append(self._current)
        if params:
            self.log_params(params)
        if tags:
            self.set_tags(tags)
        return self.run_id

    def log_params(self, params: dict):
        if self._current is None:
            raise RuntimeError("log_params 前需要 start_run")
        self._current["params"].update({k: str(v) for k, v in params.items()})

    def log_metrics(self, metrics: dict, step: int | None = None):
        if self._current is None:
            raise RuntimeError("log_metrics 前需要 start_run")
        self._current["metrics"].append({"step": step, "metrics": dict(metrics)})

    def log_artifact(self, path: str | Path, artifact_path: str | None = None):
        if self._current is None:
            raise RuntimeError("log_artifact 前需要 start_run")
        self._current["artifacts"].append((str(path), artifact_path))

    def log_artifacts(self, directory: str | Path, artifact_path: str | None = None):
        if self._current is None:
            raise RuntimeError("log_artifacts 前需要 start_run")
        self._current["artifacts"].append((str(directory), artifact_path))

    def set_tags(self, tags: dict):
        if self._current is None:
            raise RuntimeError("set_tags 前需要 start_run")
        self._current["tags"].update({k: str(v) for k, v in tags.items()})

    def end_run(self, status: str = "FINISHED"):
        if self._current is not None:
            self._current["status"] = status
