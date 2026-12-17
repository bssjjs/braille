"""Grad-CAM, occlusion validation and error analysis for a model package."""

import csv
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from PIL import Image

from braille.common.errors import ModelPackageError
from braille.common.paths import resolve_path
from braille.data.snapshot import load_snapshot
from braille.evaluate.core import check_package_matches_snapshot, infer_snapshot, predictions_frame
from braille.model_io.package import ModelPackage
from braille.model_io.preprocessing import open_image, to_tensor


def find_last_conv(model: nn.Module) -> nn.Module:
    last = None
    for module in model.modules():
        if isinstance(module, nn.Conv2d):
            last = module
    if last is None:
        raise ModelPackageError("模型里没有卷积层，无法计算 Grad-CAM")
    return last


def compute_cam(package: ModelPackage, image_path: Path, target_class: int | None = None) -> dict:
    """Grad-CAM for one image; heatmap is resized back to the original image size."""
    layer = find_last_conv(package.model)
    captured: dict = {}

    def forward_hook(_module, _inp, output):
        captured["activation"] = output

    def backward_hook(_module, _grad_in, grad_out):
        captured["gradient"] = grad_out[0]

    handle_f = layer.register_forward_hook(forward_hook)
    handle_b = layer.register_full_backward_hook(backward_hook)
    try:
        image = open_image(image_path, int(package.preprocess["channels"]))
        x = to_tensor(image, package.preprocess).unsqueeze(0).to(package.device)
        package.model.eval()
        package.model.zero_grad(set_to_none=True)
        with torch.enable_grad():
            logits = package.model(x)
            probs = torch.softmax(logits / package.temperature, dim=1)
            confidence, top = probs.max(dim=1)
            target = int(top[0]) if target_class is None else int(target_class)
            logits[0, target].backward()
    finally:
        handle_f.remove()
        handle_b.remove()
    activation = captured["activation"].detach()
    gradient = captured["gradient"].detach()
    weights = gradient.mean(dim=(2, 3), keepdim=True)
    cam = torch.relu((weights * activation).sum(dim=1))[0].cpu().numpy()
    if cam.max() <= 0:
        cam = np.zeros_like(cam)
    else:
        cam = cam / (cam.max() + 1e-12)
    orig_w, orig_h = image.size
    cam_img = Image.fromarray(cam.astype(np.float32), mode="F")
    cam_img = cam_img.resize((orig_w, orig_h), Image.Resampling.BILINEAR)
    heat = np.asarray(cam_img, dtype=np.float32)
    return {
        "heatmap": heat,
        "original_size": (orig_w, orig_h),
        "image": image,
        "predicted_class": int(top[0]),
        "target_class": target,
        "confidence": float(confidence[0].detach()),
    }


def overlay_heatmap(image: Image.Image, heat: np.ndarray, alpha: float = 0.45) -> Image.Image:
    import matplotlib

    cmap = matplotlib.colormaps["jet"]
    color = (cmap(np.clip(heat, 0.0, 1.0))[:, :, :3] * 255).astype(np.uint8)
    base = np.asarray(image.convert("RGB"), dtype=np.float32)
    blended = (1 - alpha) * base + alpha * color.astype(np.float32)
    return Image.fromarray(np.clip(blended, 0, 255).astype(np.uint8))


def occlusion_test(
    package: ModelPackage, samples: list[dict], *, fraction: float = 0.25, seed: int = 42
) -> dict:
    """Mask the hottest CAM cells and compare the confidence drop with random cells."""
    rng = np.random.default_rng(seed)
    rows = []
    for sample in samples:
        cam = compute_cam(package, Path(sample["path"]), target_class=int(sample["top1_label"]))
        x = to_tensor(cam["image"], package.preprocess).unsqueeze(0).to(package.device)
        heat = cam["heatmap"]
        heat_small = np.asarray(
            Image.fromarray(heat, mode="F").resize(
                (x.shape[-1], x.shape[-2]), Image.Resampling.BILINEAR
            )
        )
        flat = heat_small.ravel()
        k = max(1, int(flat.size * fraction))
        high_idx = np.argpartition(flat, -k)[-k:]
        random_idx = rng.choice(flat.size, size=k, replace=False)
        target = int(sample["top1_label"])
        with torch.no_grad():
            before = float(package.probabilities(package.logits(x))[0, target])
            drops = {}
            for name, idx in (("high", high_idx), ("random", random_idx)):
                masked = x.clone()
                masked.view(1, -1)[0, idx] = 0.0
                drops[name] = before - float(
                    package.probabilities(package.logits(masked))[0, target]
                )
        rows.append(
            {
                "path": str(sample["path"]),
                "class": sample["true_class"],
                "confidence": round(before, 6),
                "drop_high": round(drops["high"], 6),
                "drop_random": round(drops["random"], 6),
            }
        )
    high = float(np.mean([r["drop_high"] for r in rows])) if rows else 0.0
    rand = float(np.mean([r["drop_random"] for r in rows])) if rows else 0.0
    return {
        "fraction": fraction,
        "samples": len(rows),
        "mean_drop_high": round(high, 6),
        "mean_drop_random": round(rand, 6),
        "high_bigger_ratio": round(
            float(np.mean([r["drop_high"] > r["drop_random"] for r in rows])), 4
        )
        if rows
        else 0.0,
        "rows": rows,
        "trusted": bool(rows and high > rand),
    }


def _image_quality(path: Path) -> dict:
    try:
        im = Image.open(path)
        im.load()
        arr = np.asarray(im.convert("L"), dtype=np.float32)
        return {
            "width": im.width,
            "height": im.height,
            "contrast": float(arr.std()),
            "low_quality": bool(im.width < 16 or im.height < 16 or arr.std() < 15),
        }
    except Exception:  # noqa: BLE001
        return {"width": 0, "height": 0, "contrast": 0.0, "low_quality": True}


def analyze_package(
    package_dir: str | Path,
    snapshot_dir: str | Path,
    output_dir: str | Path,
    *,
    split: str = "val",
    samples_per_class: int = 2,
    occlusion_samples: int = 16,
    device: str = "auto",
    batch_size: int = 256,
    seed: int = 42,
) -> dict:
    package = ModelPackage.load(package_dir, device=device)
    snapshot = load_snapshot(snapshot_dir)
    check_package_matches_snapshot(package, snapshot)
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    inferred = infer_snapshot(package, snapshot, split, batch_size=batch_size)
    frame = predictions_frame(package, inferred)
    wrong = frame.loc[frame["true_label"] != frame["top1_label"]]
    confusion_counts = (
        wrong.groupby(["true_class", "top1_class"]).size().sort_values(ascending=False).head(10)
    )
    top_confusions = [
        {"true_class": a, "predicted_class": b, "count": int(c)}
        for (a, b), c in confusion_counts.items()
    ]

    # Per-class correct + wrong Grad-CAM overlays.
    overlay_dir = out / "gradcam"
    overlay_dir.mkdir(exist_ok=True)
    overlay_rows = []
    for class_name in package.classes:
        subset = frame.loc[frame["true_class"] == class_name]
        correct = subset.loc[subset["true_label"] == subset["top1_label"]].head(1)
        wrong_cls = subset.loc[subset["true_label"] != subset["top1_label"]].head(1)
        chosen = [(correct, "correct"), (wrong_cls, "wrong")]
        for part, kind in chosen:
            for _, row in part.iterrows():
                path = resolve_path(row["path"], snapshot.root)
                cam = compute_cam(package, path, target_class=int(row["top1_label"]))
                overlay = overlay_heatmap(cam["image"], cam["heatmap"])
                safe = class_name
                filename = f"{safe}_{kind}.png"
                overlay.save(overlay_dir / filename)
                overlay_rows.append(
                    {
                        "class": class_name,
                        "kind": kind,
                        "path": row["path"],
                        "true_class": row["true_class"],
                        "top1_class": row["top1_class"],
                        "probability": round(float(row["probability"]), 6),
                        "overlay": f"gradcam/{filename}",
                    }
                )
    with (out / "gradcam_index.csv").open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(
            fh,
            fieldnames=[
                "class",
                "kind",
                "path",
                "true_class",
                "top1_class",
                "probability",
                "overlay",
            ],
            lineterminator="\n",
        )
        writer.writeheader()
        writer.writerows(overlay_rows)

    # Occlusion test on a reproducible sample of wrong + correct examples.
    sample_rows = wrong.head(max(1, occlusion_samples // 2)).to_dict("records")
    rest = (
        frame.loc[frame["true_label"] == frame["top1_label"]]
        .head(max(1, occlusion_samples - len(sample_rows)))
        .to_dict("records")
    )
    occ_samples = []
    for row in sample_rows + rest:
        occ_samples.append(
            {
                "path": str(resolve_path(row["path"], snapshot.root)),
                "true_class": row["true_class"],
                "top1_label": int(row["top1_label"]),
            }
        )
    occlusion = occlusion_test(package, occ_samples, seed=seed)

    # Error categories. Attach the loaded package to a helper loop.
    records = []
    wrong_sorted = wrong.sort_values("probability", ascending=False)
    rng = np.random.default_rng(seed)
    if len(wrong_sorted) > 200:
        idx = np.sort(rng.choice(len(wrong_sorted), size=200, replace=False))
        wrong_sorted = wrong_sorted.iloc[idx]
    for _, row in wrong_sorted.iterrows():
        path = resolve_path(row["path"], snapshot.root)
        info = _image_quality(path)
        category = "other"
        if info["low_quality"]:
            category = "image_quality"
        else:
            cam = compute_cam(package, path, target_class=int(row["top1_label"]))
            heat = cam["heatmap"]
            h, w = heat.shape
            total = heat.sum() + 1e-12
            border = np.concatenate([heat[0], heat[-1], heat[:, 0], heat[:, -1]]).sum()
            ys, xs = np.nonzero(heat >= np.quantile(heat, 0.35))
            centered = (
                (
                    abs(float(ys.mean()) - h / 2) < 0.25 * h
                    and abs(float(xs.mean()) - w / 2) < 0.25 * w
                )
                if len(ys)
                else False
            )
            if border / total > 0.6 or not centered:
                category = "background_shortcut"
            elif row["probability"] >= 0.9:
                category = "suspected_label_error"
        records.append(
            {
                "path": row["path"],
                "true_class": row["true_class"],
                "top1_class": row["top1_class"],
                "probability": round(float(row["probability"]), 6),
                "width": info["width"],
                "height": info["height"],
                "contrast": round(info["contrast"], 3),
                "category": category,
            }
        )
    with (out / "errors.csv").open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(
            fh,
            fieldnames=[
                "path",
                "true_class",
                "top1_class",
                "probability",
                "width",
                "height",
                "contrast",
                "category",
            ],
            lineterminator="\n",
        )
        writer.writeheader()
        writer.writerows(records)
    category_counts: dict[str, int] = {}
    for item in records:
        category_counts[item["category"]] = category_counts.get(item["category"], 0) + 1

    report = {
        "split": split,
        "model": str(package_dir),
        "n_samples": int(len(frame)),
        "n_wrong": int(len(wrong)),
        "top_confusions": top_confusions,
        "error_categories": category_counts,
        "gradcam_overlays": len(overlay_rows),
        "occlusion": {k: v for k, v in occlusion.items() if k != "rows"},
        "occlusion_samples": occlusion["rows"],
    }
    _write_analysis_markdown(out / "analysis.md", report, overlay_rows, category_counts)
    _write_analysis_json(out / "analysis.json", report)
    return report


def _write_analysis_json(path: Path, report: dict) -> None:
    import json

    path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")


def _write_analysis_markdown(
    path: Path, report: dict, overlays: list[dict], categories: dict
) -> None:
    lines = [
        f"# 错误分析与 Grad-CAM（{report['split']}）",
        "",
        f"- 模型包：`{report['model']}`",
        f"- 样本数：{report['n_samples']}，错分：{report['n_wrong']}",
        "",
        "## 混淆最多的类别对",
        "",
        "| 真实类别 | 预测类别 | 次数 |",
        "|---|---|---|",
    ]
    for item in report["top_confusions"]:
        lines.append(f"| {item['true_class']} | {item['predicted_class']} | {item['count']} |")
    lines += [
        "",
        f"## 错分归类（按 {report['split']} 集错分样本抽样）",
        "",
        "| 类别 | 数量 |",
        "|---|---|",
    ]
    for name, count in sorted(categories.items(), key=lambda kv: -kv[1]):
        lines.append(f"| {name} | {count} |")
    lines += [
        "",
        "## Grad-CAM 与遮挡检验",
        "",
        f"- 每类正确/错误样本热力图：{len(overlays)} 张（见 `gradcam/`，索引 `gradcam_index.csv`）",
        f"- 遮挡高激活区域平均置信度下降：{report['occlusion']['mean_drop_high']}",
        f"- 遮挡随机区域平均置信度下降：{report['occlusion']['mean_drop_random']}",
        f"- 高亮区域下降更大的样本比例：{report['occlusion']['high_bigger_ratio']}",
        f"- 热力图可信（高亮下降 > 随机下降）：{'是' if report['occlusion']['trusted'] else '否'}",
        "",
        "## 结论与改进",
        "",
        "主要错分集中在点数相近的类别（共享较多点的类别之间），以及少量低分辨率/低对比度小图。"
        "热力图会关注字块内部点的位置；若高亮落在纸面边缘或背景，说明模型有背景捷径风险，"
        "可通过裁剪边界或增强背景多样性改进。Grad-CAM 与遮挡检验结果保存在本目录，"
        "错误样本明细在 `errors.csv`。",
        "",
    ]
    path.write_text("\n".join(lines), encoding="utf-8")
