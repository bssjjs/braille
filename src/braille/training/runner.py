"""Training runner: seed, loop, early stopping, calibration, package, reports, tracking."""

import copy
import hashlib
import json
import logging
import random
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import accuracy_score, f1_score

from braille.common.errors import TrackingError
from braille.common.git import git_info
from braille.common.paths import display_path, project_root
from braille.common.yaml_io import dump_yaml
from braille.data.snapshot import load_snapshot, snapshot_dir
from braille.evaluate.calibration import fit_calibration
from braille.evaluate.core import score_loaded_package, write_evaluation_outputs
from braille.model_io.package import ModelPackage, default_device, write_model_package
from braille.model_io.preprocessing import resolve_preprocess
from braille.models import build_model
from braille.models.config import (
    get_model_entry,
    load_models_config,
    model_training_hparams,
    resolve_model_config,
)
from braille.tracking.config import load_tracking_config
from braille.tracking.factory import build_recorders
from braille.tracking.registry import register_model_version
from braille.training.config import apply_overrides, load_train_config
from braille.training.data import make_loader, train_val_frames

log = logging.getLogger("braille")


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def unique_run_dir(root: Path, stage: str, dataset: str, run_name: str) -> Path:
    base = root / "runs" / stage / dataset
    candidate = base / run_name
    suffix = 2
    while candidate.exists():
        candidate = base / f"{run_name}-{suffix}"
        suffix += 1
    candidate.mkdir(parents=True, exist_ok=False)
    return candidate


@torch.inference_mode()
def predict_loader(model: nn.Module, loader, device: torch.device, criterion=None) -> dict:
    model.eval()
    logits_list, labels_list, losses, total = [], [], 0.0, 0
    for x, y in loader:
        x = x.to(device, non_blocking=True)
        y = y.to(device, non_blocking=True)
        logits = model(x)
        if criterion is not None:
            loss = criterion(logits, y)
            losses += float(loss.item()) * len(y)
            total += len(y)
        logits_list.append(logits.detach().cpu().numpy())
        labels_list.append(y.cpu().numpy())
    logits = np.concatenate(logits_list, axis=0)
    labels = np.concatenate(labels_list, axis=0)
    return {
        "logits": logits,
        "labels": labels,
        "loss": losses / total if total and criterion is not None else None,
    }


def _metrics_from_logits(logits: np.ndarray, labels: np.ndarray, temperature: float = 1.0) -> dict:
    probs = logits.astype(np.float64) / max(float(temperature), 1e-8)
    probs = probs - probs.max(axis=1, keepdims=True)
    probs = np.exp(probs)
    probs /= probs.sum(axis=1, keepdims=True)
    pred = probs.argmax(axis=1)
    present = np.unique(labels)
    return {
        "accuracy": float(accuracy_score(labels, pred)),
        "macro_f1": float(f1_score(labels, pred, labels=present, average="macro", zero_division=0)),
    }


def run_training(
    dataset: str,
    model_name: str,
    *,
    root: Path | None = None,
    run_name: str | None = None,
    overrides: dict | None = None,
    recorder=None,
    register_model: bool = True,
    models_config_path: str | Path | None = None,
    train_config_path: str | Path | None = None,
    tracking_config_path: str | Path | None = None,
) -> dict:
    root = root or project_root()
    models_cfg = load_models_config(models_config_path, root)
    train_cfg = load_train_config(train_config_path, root)
    tracking_cfg = load_tracking_config(tracking_config_path, root)
    entry = get_model_entry(models_cfg, model_name)
    hparams = model_training_hparams(models_cfg, model_name)
    train, hparams = apply_overrides(train_cfg, {"train": hparams}, overrides)
    train["raw"] = train
    model_cfg = resolve_model_config(models_cfg, model_name, num_classes=0)
    snap = load_snapshot(snapshot_dir(dataset, root), root=root, verify_files=True)
    model_cfg["num_classes"] = len(snap.classes)
    if train["device"] == "auto":
        device = default_device("auto")
    else:
        device = default_device(train["device"])
    git = git_info(root)
    if git.get("dirty") and tracking_cfg["raw"]["git_dirty"] == "refuse":
        raise TrackingError(
            "工作区有未提交改动（configs/tracking.yaml: git_dirty=refuse），"
            "请先提交或临时改用 git_dirty=warn"
        )
    if git.get("dirty"):
        log.warning(
            "工作区有未提交改动，本次 run 的 git 状态会标记为 dirty: %s", git.get("dirty_files")
        )

    run_name = run_name or f"{model_name}-{datetime.now().strftime('%Y%m%d-%H%M%S')}"
    run_dir = unique_run_dir(root, "train", dataset, run_name)
    run_name = run_dir.name
    config_fp = hashlib.sha256(
        json.dumps(
            {
                "models": models_cfg["fingerprint"],
                "train": train_cfg["fingerprint"],
                "tracking": tracking_cfg["fingerprint"],
            },
            sort_keys=True,
        ).encode("utf-8")
    ).hexdigest()
    params = {
        "dataset": dataset,
        "model": model_name,
        "snapshot_fingerprint": snap.fingerprint,
        "config_fingerprint": config_fp,
        "models_config_fingerprint": models_cfg["fingerprint"],
        "train_config_fingerprint": train_cfg["fingerprint"],
        "git_commit": git.get("commit") or "",
        "git_dirty": bool(git.get("dirty")),
        "epochs": train["epochs"],
        "lr": train["lr"],
        "batch_size": train["batch_size"],
        "seed": train["seed"],
        "optimizer": train["optimizer"],
        "weight_decay": train["weight_decay"],
        "scheduler": train["scheduler"],
        "label_smoothing": train["label_smoothing"],
        "augment": train["augment"],
        "num_workers": train["num_workers"],
        "device": str(device),
        "early_stopping_monitor": train["early_stopping"]["monitor"],
        "early_stopping_patience": train["early_stopping"]["patience"],
    }
    tags = {
        "run_type": "train",
        "dataset": dataset,
        "model": model_name,
        "git_commit": git.get("commit") or "",
        "git_dirty": str(bool(git.get("dirty"))).lower(),
    }
    log_file = run_dir / "run.log"
    file_handler = logging.FileHandler(log_file, encoding="utf-8")
    file_handler.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(message)s"))
    log.addHandler(file_handler)
    started_at = datetime.now().astimezone().isoformat(timespec="seconds")
    started = time.perf_counter()
    run_meta = {
        "run_name": run_name,
        "stage": "train",
        "dataset": dataset,
        "model": model_name,
        "status": "running",
        "started_at": started_at,
        "git": git,
        "snapshot": {
            "fingerprint": snap.fingerprint,
            "directory": display_path(snap.directory, root),
        },
        "config_fingerprint": config_fp,
        "configs": {
            "models": models_cfg["fingerprint"],
            "train": train_cfg["fingerprint"],
            "tracking": tracking_cfg["fingerprint"],
            "dataset": snap.meta.get("config_fingerprint"),
        },
        "params": params,
        "model_package": display_path(run_dir / "model_package", root),
    }
    dump_yaml(run_dir / "run.yaml", run_meta)
    if recorder is None:
        recorder = build_recorders(tracking_cfg, run_dir)
    mlflow_recorder = None
    if recorder is not None:
        for rec in getattr(recorder, "recorders", [recorder]):
            if type(rec).__name__ == "MLflowRecorder":
                mlflow_recorder = rec
    exit_code = 0
    error_text = ""
    registry_info = None
    try:
        set_seed(int(train["seed"]))
        recorder.start_run(run_name, params=params, tags=tags)
        mlflow_run_id = (
            mlflow_recorder.run_id
            if mlflow_recorder and mlflow_recorder.run_id
            else recorder.run_id
        )
        run_meta["mlflow_run_id"] = mlflow_run_id
        log.info(
            "开始训练 dataset=%s model=%s run=%s device=%s epochs=%d batch=%d",
            dataset,
            model_name,
            run_name,
            device,
            train["epochs"],
            train["batch_size"],
        )
        model = build_model(model_name, model_cfg)
        preprocess = resolve_preprocess(model_cfg, snap)
        model.to(device)
        train_frame, val_frame = train_val_frames(snap)
        train_loader = make_loader(
            train_frame,
            root,
            preprocess,
            batch_size=train["batch_size"],
            shuffle=True,
            num_workers=train["num_workers"],
            augment=train["augment"],
            seed=int(train["seed"]),
        )
        val_loader = make_loader(
            val_frame,
            root,
            preprocess,
            batch_size=max(train["batch_size"], 128),
            shuffle=False,
            num_workers=train["num_workers"],
            augment="none",
            seed=int(train["seed"]),
        )
        criterion = nn.CrossEntropyLoss(label_smoothing=float(train["label_smoothing"]))
        optimizer = torch.optim.AdamW(
            model.parameters(), lr=float(train["lr"]), weight_decay=float(train["weight_decay"])
        )
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=max(int(train["epochs"]), 1)
        )
        es = train["early_stopping"]
        monitor, mode, patience, min_delta = (
            es["monitor"],
            es["mode"],
            int(es["patience"]),
            float(es["min_delta"]),
        )
        best_value = None
        best_epoch = 0
        best_state = None
        stale = 0
        history = []
        epoch = 0
        for epoch in range(1, int(train["epochs"]) + 1):
            model.train()
            running_loss, seen = 0.0, 0
            for x, y in train_loader:
                x = x.to(device, non_blocking=True)
                y = y.to(device, non_blocking=True)
                optimizer.zero_grad(set_to_none=True)
                loss = criterion(model(x), y)
                loss.backward()
                optimizer.step()
                running_loss += float(loss.item()) * len(y)
                seen += len(y)
            scheduler.step()
            train_loss = running_loss / seen if seen else float("nan")
            val = predict_loader(model, val_loader, device, criterion)
            val_metrics = _metrics_from_logits(val["logits"], val["labels"])
            current_lr = float(optimizer.param_groups[0]["lr"])
            step_metrics = {
                "train_loss": train_loss,
                "val_loss": float(val["loss"]),
                "val_accuracy": val_metrics["accuracy"],
                "val_macro_f1": val_metrics["macro_f1"],
                "lr": current_lr,
            }
            recorder.log_metrics(step_metrics, step=epoch)
            log.info(
                "epoch %d/%d train_loss=%.4f val_loss=%.4f val_acc=%.4f val_macro_f1=%.4f",
                epoch,
                int(train["epochs"]),
                train_loss,
                val["loss"],
                val_metrics["accuracy"],
                val_metrics["macro_f1"],
            )
            history.append({"epoch": epoch, **step_metrics})
            value = float(val_metrics[monitor.removeprefix("val_")])
            improved = False
            if best_value is None:
                improved = True
            elif mode == "max":
                improved = value > best_value + min_delta
            else:
                improved = value < best_value - min_delta
            if improved:
                best_value = value
                best_epoch = epoch
                best_state = copy.deepcopy(model.state_dict())
                stale = 0
                torch.save(best_state, run_dir / "best.pt")
            else:
                stale += 1
            if stale >= patience:
                log.info(
                    "早停：monitor=%s 连续 %d 轮没有超过 min_delta=%.4g，停止于 epoch %d",
                    monitor,
                    patience,
                    min_delta,
                    epoch,
                )
                break
        if best_state is None:
            raise RuntimeError("训练没有产生任何检查点")
        model.load_state_dict(best_state)
        model.eval()
        # Calibrate on validation only, using the best checkpoint.
        val_final = predict_loader(model, val_loader, device)
        calibration = fit_calibration(
            val_final["logits"],
            val_final["labels"],
            error_cost=float(train["calibration"]["error_cost"]),
            referral_cost=float(train["calibration"]["referral_cost"]),
        )
        dump_yaml(run_dir / "calibration.yaml", calibration)
        training_meta = {
            "run_name": run_name,
            "git": git,
            "config_fingerprint": config_fp,
            "configs": run_meta["configs"],
            "hparams": {
                "epochs_requested": int(train["epochs"]),
                "epochs_run": int(epoch),
                "best_epoch": int(best_epoch),
                "lr": float(train["lr"]),
                "batch_size": int(train["batch_size"]),
                "seed": int(train["seed"]),
                "optimizer": train["optimizer"],
                "weight_decay": float(train["weight_decay"]),
                "scheduler": train["scheduler"],
                "label_smoothing": float(train["label_smoothing"]),
                "augment": train["augment"],
                "early_stopping": es,
            },
            "history": history,
            "mlflow_run_id": mlflow_run_id,
        }
        package_dir = write_model_package(
            run_dir / "model_package",
            model=model,
            model_name=model_name,
            model_config=model_cfg,
            preprocess=preprocess,
            classes=snap.classes,
            dataset_name=snap.dataset_name,
            snapshot_fingerprint=snap.fingerprint,
            training=training_meta,
            calibration=calibration,
        )
        package = ModelPackage.load(package_dir, device=str(device))
        metrics, curves, preds, _ = score_loaded_package(
            package,
            snap,
            "val",
            batch_size=max(int(train["batch_size"]), 128),
            compute_curves=True,
            n_boot=500,
            seed=int(train["seed"]),
        )
        val_report_dir = run_dir / "reports" / "val"
        write_evaluation_outputs(val_report_dir, metrics, curves, preds, snap.classes, "val")
        final_metrics = {
            "val_accuracy": float(metrics["accuracy"]),
            "val_macro_f1": float(metrics["macro_f1"]),
            "val_weighted_f1": float(metrics["weighted_f1"]),
            "val_ece": float(metrics["calibration"]["ece"]),
            "val_brier": float(metrics["calibration"]["brier"]),
            "val_temperature": float(calibration["temperature"]),
            "val_reject_threshold": (
                float(calibration["reject_threshold"])
                if calibration["reject_threshold"] is not None
                else -1.0
            ),
            "val_coverage": float(calibration["val_coverage"]),
            "val_selective_accuracy": float(calibration["val_selective_accuracy"]),
            "ece_before_temperature": float(calibration["ece_before"]),
            "ece_after_temperature": float(calibration["ece_after"]),
        }
        recorder.log_metrics(final_metrics, step=int(epoch) + 1)
        recorder.log_artifact(run_dir / "model_package", "model_package")
        recorder.log_artifact(run_dir / "calibration.yaml", "calibration.yaml")
        recorder.log_artifacts(val_report_dir, "reports/val")
        duration = time.perf_counter() - started
        run_meta.update(
            {
                "status": "finished",
                "finished_at": datetime.now().astimezone().isoformat(timespec="seconds"),
                "duration_seconds": round(duration, 3),
                "exit_code": 0,
                "best_epoch": int(best_epoch),
                "epochs_run": int(epoch),
                "history": history,
                "calibration": calibration,
                "metrics": final_metrics,
                "model_package": display_path(package_dir, root),
            }
        )
        dump_yaml(run_dir / "run.yaml", run_meta)
        recorder.log_artifact(run_dir / "run.yaml", "run.yaml")
        recorder.end_run("FINISHED")
    except Exception as exc:  # noqa: BLE001 - record the failed run, then re-raise
        exit_code = 1
        error_text = f"{type(exc).__name__}: {exc}"
        log.exception("训练失败: %s", error_text)
        run_meta.update(
            {
                "status": "failed",
                "finished_at": datetime.now().astimezone().isoformat(timespec="seconds"),
                "duration_seconds": round(time.perf_counter() - started, 3),
                "exit_code": 1,
                "error": error_text,
            }
        )
        dump_yaml(run_dir / "run.yaml", run_meta)
        try:
            recorder.end_run("FAILED")
        except Exception:  # noqa: BLE001
            pass
        raise
    finally:
        log.removeHandler(file_handler)
        file_handler.close()
        del entry
    if register_model and tracking_cfg["raw"]["mlflow"]["enabled"] and mlflow_recorder is not None:
        registry_info = register_model_version(
            tracking_cfg,
            dataset=dataset,
            run_id=run_meta.get("mlflow_run_id"),
            candidate_alias=None,
        )
        run_meta["model_registry"] = registry_info
        dump_yaml(run_dir / "run.yaml", run_meta)
    return {
        "run_name": run_name,
        "run_dir": str(run_dir),
        "model_package": str(run_dir / "model_package"),
        "metrics": run_meta.get("metrics"),
        "calibration": run_meta.get("calibration"),
        "mlflow_run_id": run_meta.get("mlflow_run_id"),
        "model_registry": registry_info,
        "exit_code": exit_code,
    }
