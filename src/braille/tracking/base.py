from abc import ABC, abstractmethod
from pathlib import Path


class Recorder(ABC):
    """Recording interface: training code only talks to this."""

    run_id: str | None = None

    @abstractmethod
    def start_run(self, run_name: str, params: dict | None = None, tags: dict | None = None):
        pass

    @abstractmethod
    def log_params(self, params: dict):
        pass

    @abstractmethod
    def log_metrics(self, metrics: dict, step: int | None = None):
        pass

    @abstractmethod
    def log_artifact(self, path: str | Path, artifact_path: str | None = None):
        pass

    @abstractmethod
    def log_artifacts(self, directory: str | Path, artifact_path: str | None = None):
        pass

    @abstractmethod
    def set_tags(self, tags: dict):
        pass

    @abstractmethod
    def end_run(self, status: str = "FINISHED"):
        pass
