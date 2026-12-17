"""Evaluation on a snapshot: load package -> verify -> infer -> metrics -> report."""

import json
from pathlib import Path

import numpy as np
import pandas as pd

from braille.common.errors import SnapshotMismatch
from braille.common.paths import project_root
from braille.data.snapshot import load_snapshot
from braille.evaluate.metrics import compute_metrics
from braille.model_io.package import ModelPackage


def check_package_matches_snapshot(package: ModelPackage, snapshot) -> None:
    if package.dataset_name != snapshot.dataset_name:
        raise SnapshotMismatch(
            f"模型包数据集是 {package.dataset_name!r}，快照数据集是 {snapshot.dataset_name!r}"
        )
    if package.snapshot_fingerprint != snapshot.fingerprint:
        raise SnapshotMismatch(
            "模型包快照指纹与当前快照不一致："
            f"模型包 {package.snapshot_fingerprint[:12]}…，当前 {snapshot.fingerprint[:12]}…；"
            "请用同一份快照重新训练/评估"
        )
    if package.classes != snapshot.classes:
        raise SnapshotMismatch("模型包类别表与快照类别表不一致")


def infer_snapshot(
    package: ModelPackage,
    snapshot,
    split: str,
    *,
    batch_size: int = 256,
    known_only: bool = True,
) -> dict:
    check_package_matches_snapshot(package, snapshot)
    rows = snapshot.rows(split=split, known_only=known_only)
    if rows.empty:
        raise SnapshotMismatch(f"split {split!r} 没有可用于推断的样本")
    from braille.model_io.preprocessing import load_batch

    paths = rows["path"].tolist()
    logits_list = []
    for start in range(0, len(paths), batch_size):
        batch_paths = paths[start : start + batch_size]
        x = load_batch(batch_paths, package.preprocess, root=snapshot.root)
        logits = package.logits(x)
        logits_list.append(logits.detach().cpu().numpy())
    logits = np.concatenate(logits_list, axis=0)
    probs = (
        package.probabilities(__import__("torch").from_numpy(logits).to(package.device))
        .detach()
        .cpu()
        .numpy()
    )
    return {
        "rows": rows,
        "logits": logits,
        "probs": probs,
        "y_true": rows["label"].to_numpy(dtype=int),
        "paths": paths,
    }


def predictions_frame(package: ModelPackage, inferred: dict) -> pd.DataFrame:
    y_true = inferred["y_true"]
    probs = inferred["probs"]
    classes = package.classes
    top = probs.argmax(axis=1)
    confidence = probs.max(axis=1)
    threshold = package.reject_threshold
    abstained = np.zeros(len(top), dtype=bool) if threshold is None else (confidence < threshold)
    rows = inferred["rows"]
    frame = pd.DataFrame(
        {
            "path": inferred["paths"],
            "true_class": rows["class_name"].tolist(),
            "true_label": y_true,
            "top1_class": [classes[int(i)] for i in top],
            "top1_label": top.astype(int),
            "probability": [round(float(v), 6) for v in confidence],
            "abstained": abstained,
            "predicted_class": [
                "交人工" if bool(flag) else classes[int(i)] for i, flag in zip(top, abstained)
            ],
        }
    )
    return frame


def score_loaded_package(
    package: ModelPackage,
    snapshot,
    split: str,
    *,
    batch_size: int = 256,
    compute_curves: bool = True,
    n_boot: int = 1000,
    seed: int = 42,
) -> tuple[dict, dict, pd.DataFrame, dict]:
    inferred = infer_snapshot(package, snapshot, split, batch_size=batch_size)
    probs = inferred["probs"]
    y_true = inferred["y_true"]
    y_pred = probs.argmax(axis=1)
    calibration = package.meta.get("calibration") or {}
    threshold = package.reject_threshold
    error_cost = calibration.get("error_cost")
    referral_cost = calibration.get("referral_cost")
    metrics, curves = compute_metrics(
        y_true,
        y_pred,
        probs,
        package.classes,
        split=split,
        threshold=threshold,
        error_cost=error_cost,
        referral_cost=referral_cost,
        compute_curves=compute_curves,
        n_boot=n_boot,
        seed=seed,
    )
    metrics["model"] = {
        "name": package.meta["model"]["name"],
        "directory": package.display_path(snapshot.root),
    }
    metrics["dataset"] = {
        "name": snapshot.dataset_name,
        "snapshot_fingerprint": snapshot.fingerprint,
    }
    preds = predictions_frame(package, inferred)
    return metrics, curves, preds, inferred


def evaluate_package(
    package_dir: str | Path,
    snapshot_dir: str | Path,
    split: str,
    output_dir: str | Path,
    *,
    root: Path | None = None,
    device: str = "auto",
    batch_size: int = 256,
    n_boot: int = 1000,
    seed: int = 42,
    write: bool = True,
) -> dict:
    root = root or project_root()
    package = ModelPackage.load(package_dir, device=device)
    snapshot = load_snapshot(snapshot_dir, root=root, verify_files=True)
    metrics, curves, preds, _ = score_loaded_package(
        package,
        snapshot,
        split,
        batch_size=batch_size,
        compute_curves=True,
        n_boot=n_boot,
        seed=seed,
    )
    if write:
        write_evaluation_outputs(Path(output_dir), metrics, curves, preds, package.classes, split)
        metrics["output_dir"] = str(Path(output_dir))
    return {"metrics": metrics, "curves": curves, "predictions": preds}


def write_evaluation_outputs(
    output_dir: Path,
    metrics: dict,
    curves: dict,
    preds: pd.DataFrame,
    classes: list[str],
    split: str,
) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    preds.to_csv(output_dir / "predictions.csv", index=False, lineterminator="\n")
    (output_dir / f"evaluate_{split}.json").write_text(
        json.dumps(metrics, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    (output_dir / "curves.json").write_text(
        json.dumps(curves, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    (output_dir / f"evaluate_{split}.md").write_text(
        render_report_markdown(metrics, split), encoding="utf-8", newline="\n"
    )
    _plot_confusion(metrics, output_dir / "confusion_matrix.png")


def _plot_confusion(metrics: dict, path: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    labels = metrics["confusion_matrix"]["labels"]
    matrix = np.asarray(metrics["confusion_matrix"]["matrix"], dtype=int)
    size = max(8.0, min(22.0, len(labels) * 0.28))
    fig, ax = plt.subplots(figsize=(size, size))
    im = ax.imshow(matrix, cmap="Blues", aspect="auto")
    ax.set_xticks(range(len(labels)))
    ax.set_yticks(range(len(labels)))
    ax.set_xticklabels(labels, rotation=90, fontsize=max(4, 6.5 - len(labels) / 25))
    ax.set_yticklabels(labels, fontsize=max(4, 6.5 - len(labels) / 25))
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    ax.set_title(f"Confusion matrix ({metrics['split']}, n={metrics['n_samples']})")
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def _fmt(value, digits: int = 4) -> str:
    if value is None:
        return "—"
    if isinstance(value, float):
        return f"{value:.{digits}f}"
    return str(value)


def render_report_markdown(metrics: dict, split: str) -> str:
    lines = [
        f"# 评估报告（{split}）",
        "",
        f"- 数据集：`{metrics['dataset']['name']}`，"
        f"快照指纹 `{metrics['dataset']['snapshot_fingerprint']}`",
        f"- 模型：`{metrics['model']['name']}`，{metrics['model']['directory']}",
        f"- 样本数：{metrics['n_samples']}，类别数：{metrics['n_classes_present']}/"
        f"{metrics['n_classes_configured']}（有样本/配置）",
        f"- **Accuracy**：{_fmt(metrics['accuracy'])}",
        f"- **Macro F1（主指标）**：{_fmt(metrics['macro_f1'])}",
        f"- Macro Precision / Recall：{_fmt(metrics['macro_precision'])} / "
        f"{_fmt(metrics['macro_recall'])}",
        f"- Weighted F1：{_fmt(metrics['weighted_f1'])}；"
        f"全配置类别 Macro F1：{_fmt(metrics['macro_f1_all_classes'])}",
    ]
    ci = metrics.get("bootstrap_ci95")
    if ci:
        lines.append(
            f"- Bootstrap 95% CI（{ci['bootstrap']} 次重采样）：Macro F1 "
            f"[{_fmt(ci['macro_f1'][0])}, {_fmt(ci['macro_f1'][1])}]，Accuracy "
            f"[{_fmt(ci['accuracy'][0])}, {_fmt(ci['accuracy'][1])}]"
        )
    lines += [
        "",
        "## 校准与拒识（验证集拟合，测试集只评估）",
        "",
        f"- ECE：{_fmt(metrics['calibration']['ece'])}，"
        f"Brier：{_fmt(metrics['calibration']['brier'])}，"
        f"NLL：{_fmt(metrics['calibration']['nll'])}",
    ]
    rej = metrics["rejection"]
    if rej.get("threshold") is not None:
        lines.append(
            f"- 拒识阈值（置信度下限）：{_fmt(rej['threshold'])}；覆盖率：{_fmt(rej['coverage'])}；"
            f"接单样本准确率：{_fmt(rej['selective_accuracy'])}；交人工：{rej['referrals']} 张；"
            f"接单内错分：{rej['accepted_errors']} 张；总代价：{_fmt(rej.get('cost'), 2)}"
        )
    else:
        lines.append("- 该模型包不含拒识阈值（不交人工）")
    lines += ["", "## 错分最多的类别对", "", "| 真实类别 | 预测类别 | 次数 |", "|---|---|---:|"]
    for item in metrics["top_confusions"][:10]:
        lines.append(f"| {item['true_class']} | {item['predicted_class']} | {item['count']} |")
    lines += [
        "",
        "## 每类指标",
        "",
        "| 类别 | 支持数 | Precision | Recall | F1 | ROC AUC | AP |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for row in metrics["per_class"]:
        if row["support"] == 0:
            continue
        lines.append(
            f"| {row['class_name']} | {row['support']} | {_fmt(row['precision'])} | "
            f"{_fmt(row['recall'])} | {_fmt(row['f1'])} | {_fmt(row['roc_auc'])} | "
            f"{_fmt(row['average_precision'])} |"
        )
    lines += [
        "",
        "## 产物",
        "",
        "- `predictions.csv`（逐张预测，含 `true_class`、`predicted_class`、"
        "`probability`、`abstained`）",
        f"- `evaluate_{split}.json`（完整指标）",
        "- `curves.json`（每类 ROC/PR 采样曲线、校准可靠性图、覆盖率–准确率曲线）",
        "- `confusion_matrix.png`",
        "",
    ]
    return "\n".join(lines)
