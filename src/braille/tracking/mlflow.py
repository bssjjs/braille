import json
import posixpath
from pathlib import Path

from braille.common.errors import TrackingError
from braille.tracking.base import Recorder


def _posix(path: str | None) -> str | None:
    return None if path is None else path.replace("\\", "/")


def _flat(value) -> str:
    if value is None:
        return "null"
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, (dict, list, tuple)):
        return json.dumps(value, ensure_ascii=False, sort_keys=True)
    return str(value)


class MLflowRecorder(Recorder):
    """MLflow is the experiment backend: params, metrics, artifacts and run metadata."""

    def __init__(self, tracking_uri: str, experiment: str):
        self.tracking_uri = tracking_uri
        self.experiment = experiment
        self.run_id = None
        self._active = False

    def _mlflow(self):
        try:
            import mlflow
        except ImportError as exc:  # pragma: no cover
            raise TrackingError("MLflow 未安装，无法启用 MLflow 记录") from exc
        return mlflow

    def start_run(self, run_name: str, params: dict | None = None, tags: dict | None = None):
        mlflow = self._mlflow()
        try:
            mlflow.set_tracking_uri(self.tracking_uri)
            mlflow.set_experiment(self.experiment)
            run = mlflow.start_run(run_name=run_name)
        except Exception as exc:  # noqa: BLE001
            raise TrackingError(f"无法连接 MLflow（{self.tracking_uri}）或创建 run: {exc}") from exc
        self._active = True
        self.run_id = run.info.run_id
        if params:
            self.log_params(params)
        if tags:
            self.set_tags(tags)
        return self.run_id

    def log_params(self, params: dict):
        if not self._active:
            raise TrackingError("MLflow log_params 前需要 start_run")
        mlflow = self._mlflow()
        clean = {str(k): _flat(v)[:500] for k, v in params.items()}
        try:
            mlflow.log_params(clean)
        except Exception as exc:  # noqa: BLE001
            raise TrackingError(f"MLflow log_params 失败: {exc}") from exc

    def log_metrics(self, metrics: dict, step: int | None = None):
        if not self._active:
            raise TrackingError("MLflow log_metrics 前需要 start_run")
        mlflow = self._mlflow()
        clean = {
            str(k): float(v)
            for k, v in metrics.items()
            if isinstance(v, (int, float)) and not isinstance(v, bool)
        }
        try:
            mlflow.log_metrics(clean, step=step)
        except Exception as exc:  # noqa: BLE001
            raise TrackingError(f"MLflow log_metrics 失败: {exc}") from exc

    def log_artifact(self, path: str | Path, artifact_path: str | None = None):
        target = Path(path)
        if target.is_dir():
            self.log_artifacts(target, artifact_path)
            return
        if not self._active:
            raise TrackingError("MLflow log_artifact 前需要 start_run")
        try:
            self._mlflow().log_artifact(str(target), artifact_path=_posix(artifact_path))
        except Exception as exc:  # noqa: BLE001
            raise TrackingError(f"MLflow log_artifact 失败: {exc}") from exc

    def log_artifacts(self, directory: str | Path, artifact_path: str | None = None):
        """逐文件上传并显式使用 POSIX 相对路径，规避 Windows 反斜杠被服务端拒绝。"""
        if not self._active:
            raise TrackingError("MLflow log_artifacts 前需要 start_run")
        root = Path(directory)
        try:
            for file in sorted(p for p in root.rglob("*") if p.is_file()):
                relative = file.relative_to(root).as_posix()
                parent = posixpath.dirname(relative)
                if artifact_path:
                    parent = (
                        posixpath.join(_posix(artifact_path), parent)
                        if parent
                        else _posix(artifact_path)
                    )
                self._mlflow().log_artifact(str(file), artifact_path=parent)
        except Exception as exc:  # noqa: BLE001
            raise TrackingError(f"MLflow log_artifacts 失败: {exc}") from exc

    def set_tags(self, tags: dict):
        if not self._active:
            raise TrackingError("MLflow set_tags 前需要 start_run")
        mlflow = self._mlflow()
        try:
            mlflow.set_tags({str(k): _flat(v)[:500] for k, v in tags.items()})
        except Exception as exc:  # noqa: BLE001
            raise TrackingError(f"MLflow set_tags 失败: {exc}") from exc

    def end_run(self, status: str = "FINISHED"):
        if self._active:
            try:
                self._mlflow().end_run(status=status)
            finally:
                self._active = False
