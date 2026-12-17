"""Compare several model packages on the same snapshot and split (X15)."""

import json
import time
from pathlib import Path

import numpy as np
import torch

from braille.common.errors import SnapshotMismatch
from braille.common.paths import project_root
from braille.data.snapshot import load_snapshot
from braille.evaluate.core import score_loaded_package
from braille.model_io.package import ModelPackage


def _package_size(directory: Path) -> tuple[int, int]:
    weights = (directory / "model.pt").stat().st_size
    total = sum(p.stat().st_size for p in directory.rglob("*") if p.is_file())
    return weights, total


def _latency_ms(
    package: ModelPackage, sample_paths: list[str], root: Path, repeats: int = 20
) -> float:
    from braille.model_io.preprocessing import load_batch

    x = load_batch(sample_paths[:1], package.preprocess, root=root)
    with torch.inference_mode():
        for _ in range(3):
            package.model(x.to(package.device))
        if package.device.type == "cuda":
            torch.cuda.synchronize()
        times = []
        for _ in range(repeats):
            start = time.perf_counter()
            package.model(x.to(package.device))
            if package.device.type == "cuda":
                torch.cuda.synchronize()
            times.append((time.perf_counter() - start) * 1000.0)
    return float(np.median(times))


def compare_packages(
    package_dirs: list[str | Path],
    snapshot_dir: str | Path,
    split: str = "val",
    *,
    output_dir: str | Path | None = None,
    root: Path | None = None,
    device: str = "auto",
    batch_size: int = 256,
    seed: int = 42,
) -> dict:
    root = root or project_root()
    if len(package_dirs) < 2:
        raise ValueError("对比至少需要两个模型包")
    snapshot = load_snapshot(snapshot_dir, root=root, verify_files=True)
    results = []
    for directory in package_dirs:
        package = ModelPackage.load(directory, device=device)
        if (
            package.snapshot_fingerprint != snapshot.fingerprint
            or package.dataset_name != snapshot.dataset_name
        ):
            raise SnapshotMismatch(
                f"模型包 {directory} 的快照/数据集与本次对比使用的快照不一致，拒绝比较"
            )
        if package.classes != snapshot.classes:
            raise SnapshotMismatch(f"模型包 {directory} 的类别表与快照不一致，拒绝比较")
        metrics, _, _, inferred = score_loaded_package(
            package,
            snapshot,
            split,
            batch_size=batch_size,
            compute_curves=False,
            n_boot=0,
            seed=seed,
        )
        weights_bytes, total_bytes = _package_size(Path(directory))
        try:
            latency = _latency_ms(package, inferred["paths"], snapshot.root)
        except Exception:  # noqa: BLE001
            latency = None
        results.append(
            {
                "model": package.meta["model"]["name"],
                "directory": package.display_path(root),
                "temperature": package.temperature,
                "macro_f1": metrics["macro_f1"],
                "accuracy": metrics["accuracy"],
                "weighted_f1": metrics["weighted_f1"],
                "ece": metrics["calibration"]["ece"],
                "brier": metrics["calibration"]["brier"],
                "params": int(sum(p.numel() for p in package.model.parameters())),
                "weights_bytes": int(weights_bytes),
                "weights_mb": round(weights_bytes / (1024 * 1024), 3),
                "package_mb": round(total_bytes / (1024 * 1024), 3),
                "single_image_latency_ms": None if latency is None else round(latency, 3),
            }
        )
    ranked = sorted(
        results,
        key=lambda r: (
            -r["macro_f1"],
            r["single_image_latency_ms"]
            if r["single_image_latency_ms"] is not None
            else float("inf"),
        ),
    )
    best = ranked[0]
    close = [r for r in results if best["macro_f1"] - r["macro_f1"] <= 0.005]
    if len(close) > 1:
        latency_candidates = [r for r in close if r["single_image_latency_ms"] is not None]
        if latency_candidates:
            recommendation = min(latency_candidates, key=lambda r: r["single_image_latency_ms"])
            reason = "宏 F1 差距不超过 0.005，在近似并列中单图耗时更低"
        else:
            recommendation = best
            reason = "宏 F1 最高"
    else:
        recommendation = best
        reason = "验证集宏 F1 最高"
    report = {
        "split": split,
        "dataset": {"name": snapshot.dataset_name, "snapshot_fingerprint": snapshot.fingerprint},
        "models": results,
        "recommendation": {
            "model": recommendation["model"],
            "directory": recommendation["directory"],
            "reason": reason,
            "macro_f1": recommendation["macro_f1"],
            "single_image_latency_ms": recommendation["single_image_latency_ms"],
        },
    }
    if output_dir is not None:
        out = Path(output_dir)
        out.mkdir(parents=True, exist_ok=True)
        (out / "compare.json").write_text(
            json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
        (out / "compare.md").write_text(_render(report), encoding="utf-8", newline="\n")
    return report


def _fmt(v) -> str:
    if v is None:
        return "—"
    if isinstance(v, float):
        return f"{v:.4f}"
    return str(v)


def _render(report: dict) -> str:
    lines = [
        "# 模型对比报告",
        "",
        f"- 数据集：`{report['dataset']['name']}`，"
        f"快照指纹 `{report['dataset']['snapshot_fingerprint']}`",
        f"- 对比划分：`{report['split']}`（各模型使用同一快照、同一划分）",
        "- 说明：单图耗时指模型前向一次的墙钟时间，不含读盘/预处理；小模型可能受 Python 开销影响。",
        "",
        "| 模型 | 目录 | Macro F1 | Accuracy | Weighted F1 | ECE | 参数量 | 权重 MB | 单图 ms |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in report["models"]:
        lines.append(
            f"| {r['model']} | `{r['directory']}` | {_fmt(r['macro_f1'])} | "
            f"{_fmt(r['accuracy'])} | "
            f"{_fmt(r['weighted_f1'])} | {_fmt(r['ece'])} | {r['params']:,} | {r['weights_mb']} | "
            f"{_fmt(r['single_image_latency_ms'])} |"
        )
    rec = report["recommendation"]
    lines += [
        "",
        "## 推荐",
        "",
        f"- **{rec['model']}**（`{rec['directory']}`）：{rec['reason']}；Macro F1 "
        f"{_fmt(rec['macro_f1'])}。",
        "",
        "推荐以验证集表现和代价为准，测试集报告只用于最终交付评估。",
        "",
    ]
    return "\n".join(lines)
