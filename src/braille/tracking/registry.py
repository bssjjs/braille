"""MLflow experiment/run search and model registry helpers (X14)."""

from pathlib import Path

from braille.common.errors import ModelPackageError, TrackingError


def _mlflow():
    try:
        import mlflow
    except ImportError as exc:  # pragma: no cover
        raise TrackingError("MLflow 未安装") from exc
    return mlflow


def _cfg_parts(tracking_cfg: dict) -> tuple[str, str, str, str]:
    raw = tracking_cfg["raw"]["mlflow"]
    return raw["tracking_uri"], raw["experiment"], raw["model_name_prefix"], raw["alias"]


def _escape(value: str) -> str:
    return value.replace("\\", "\\\\").replace("'", "\\'")


def _experiment_id(client, experiment: str) -> str:
    exp = client.get_experiment_by_name(experiment)
    if exp is None:
        raise TrackingError(f"MLflow 中没有实验 {experiment!r}")
    return exp.experiment_id


def search_runs(
    tracking_cfg: dict,
    *,
    dataset: str | None = None,
    snapshot_fingerprint: str | None = None,
    git_commit: str | None = None,
    run_type: str | None = "train",
    limit: int = 50,
) -> list[dict]:
    mlflow = _mlflow()
    uri, experiment, _, _ = _cfg_parts(tracking_cfg)
    mlflow.set_tracking_uri(uri)
    client = mlflow.MlflowClient(tracking_uri=uri)
    exp_id = _experiment_id(client, experiment)
    filters = []
    if dataset:
        filters.append(f"params.dataset = '{_escape(dataset)}'")
    if snapshot_fingerprint:
        filters.append(f"params.snapshot_fingerprint = '{_escape(snapshot_fingerprint)}'")
    if git_commit:
        filters.append(f"params.git_commit = '{_escape(git_commit)}'")
    if run_type:
        filters.append(f"tags.run_type = '{_escape(run_type)}'")
    try:
        runs = client.search_runs(
            experiment_ids=[exp_id],
            filter_string=" and ".join(filters),
            order_by=["attributes.start_time DESC"],
            max_results=limit,
        )
    except Exception as exc:  # noqa: BLE001
        raise TrackingError(f"MLflow 搜索 run 失败: {exc}") from exc
    rows = []
    for run in runs:
        rows.append(
            {
                "run_id": run.info.run_id,
                "run_name": run.info.run_name,
                "status": run.info.status,
                "start_time": run.info.start_time,
                "metrics": dict(run.data.metrics),
                "params": dict(run.data.params),
                "tags": dict(run.data.tags),
                "artifact_uri": run.info.artifact_uri,
            }
        )
    return rows


def find_run_id(tracking_cfg: dict, ref: str) -> str:
    """Accept an MLflow run_id or run_name (latest matching training run)."""
    mlflow = _mlflow()
    uri, experiment, _, _ = _cfg_parts(tracking_cfg)
    client = mlflow.MlflowClient(tracking_uri=uri)
    exp_id = _experiment_id(client, experiment)
    try:
        run = client.get_run(ref) if ref else None
    except Exception:  # noqa: BLE001 - not a run_id; fall through to run-name search
        run = None
    if run is not None:
        return run.info.run_id
    runs = client.search_runs(
        experiment_ids=[exp_id],
        filter_string=f"attributes.run_name = '{_escape(ref)}'",
        order_by=["attributes.start_time DESC"],
        max_results=1,
    )
    if not runs:
        raise TrackingError(f"MLflow 中找不到 run {ref!r}")
    return runs[0].info.run_id


def register_model_version(
    tracking_cfg: dict,
    *,
    dataset: str,
    run_id: str,
    alias: str | None = None,
    candidate_alias: str | None = None,
) -> dict:
    mlflow = _mlflow()
    uri, _, prefix, default_alias = _cfg_parts(tracking_cfg)
    name = f"{prefix}{dataset}"
    mlflow.set_tracking_uri(uri)
    client = mlflow.MlflowClient(tracking_uri=uri)
    try:
        client.create_registered_model(name)
    except Exception:  # noqa: BLE001 - already exists is the normal case
        pass
    try:
        version = client.create_model_version(
            name=name, source=f"runs:/{run_id}/model_package", run_id=run_id
        )
        client.set_registered_model_alias(name, default_alias, version.version)
        if candidate_alias:
            client.set_registered_model_alias(name, candidate_alias, version.version)
        if alias:
            client.set_registered_model_alias(name, alias, version.version)
    except Exception as exc:  # noqa: BLE001
        raise TrackingError(f"注册模型版本失败: {exc}") from exc
    return {"name": name, "version": version.version, "run_id": run_id, "alias": default_alias}


def promote_alias(
    tracking_cfg: dict, *, dataset: str, run_id: str, alias: str = "champion"
) -> dict:
    mlflow = _mlflow()
    uri, _, prefix, _ = _cfg_parts(tracking_cfg)
    name = f"{prefix}{dataset}"
    client = mlflow.MlflowClient(tracking_uri=uri)
    try:
        versions = client.search_model_versions(f"name = '{_escape(name)}'")
        match = [v for v in versions if v.run_id == run_id]
        if not match:
            raise TrackingError(f"模型 {name} 还没有来自 run {run_id} 的版本，无法设置别名")
        match.sort(key=lambda v: int(v.version), reverse=True)
        version = match[0]
        client.set_registered_model_alias(name, alias, version.version)
    except TrackingError:
        raise
    except Exception as exc:  # noqa: BLE001
        raise TrackingError(f"设置模型别名失败: {exc}") from exc
    return {"name": name, "version": version.version, "run_id": run_id, "alias": alias}


def resolve_model_ref(
    ref: str | Path, tracking_cfg: dict, *, dataset: str, cache_dir: Path
) -> Path:
    """A model ref is either a local package directory or an MLflow alias."""
    path = Path(ref)
    if (path / "meta.yaml").is_file():
        return path
    if path.is_dir() and (path / "model_package" / "meta.yaml").is_file():
        return path / "model_package"
    mlflow = _mlflow()
    uri, _, prefix, _ = _cfg_parts(tracking_cfg)
    name = f"{prefix}{dataset}"
    client = mlflow.MlflowClient(tracking_uri=uri)
    try:
        version = client.get_model_version_by_alias(name, str(ref))
    except Exception as exc:  # noqa: BLE001
        raise ModelPackageError(
            f"{ref!r} 既不是本地模型包，也不是 {name} 的模型别名/版本: {exc}"
        ) from exc
    target = Path(cache_dir) / "mlflow_cache" / name / f"v{version.version}"
    package = target / "model_package"
    if not (package / "meta.yaml").is_file():
        if target.exists():
            import shutil

            shutil.rmtree(target)
        target.mkdir(parents=True, exist_ok=True)
        try:
            client.download_artifacts(version.run_id, "model_package", dst_path=str(target))
        except Exception as exc:  # noqa: BLE001
            raise ModelPackageError(f"下载模型版本 {name} v{version.version} 失败: {exc}") from exc
    if not (package / "meta.yaml").is_file():
        raise ModelPackageError(f"MLflow 模型版本缺少 model_package/meta.yaml: {target}")
    return package
