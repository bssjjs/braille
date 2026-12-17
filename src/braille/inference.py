"""Single-image and folder inference on a model package."""

import csv
from pathlib import Path

import torch

from braille.common.errors import InputError
from braille.model_io.package import ModelPackage
from braille.model_io.preprocessing import preprocess_image

IMAGE_SUFFIXES = {".png", ".jpg", ".jpeg", ".bmp", ".webp"}
FIELDS = [
    "path",
    "predicted_class",
    "class_index",
    "confidence",
    "abstained",
    "true_class",
    "error",
]


def collect_images(source: str | Path) -> list[Path]:
    source = Path(source)
    if source.is_file():
        return [source]
    if source.is_dir():
        return sorted(
            p for p in source.rglob("*") if p.is_file() and p.suffix.lower() in IMAGE_SUFFIXES
        )
    raise InputError(f"{source}: 既不是图片文件也不是目录")


def predict_paths(package: ModelPackage, paths: list[Path], *, batch_size: int = 64) -> list[dict]:
    """Predict each image; bad or mismatched images become error rows, not silent skips."""
    if not paths:
        raise InputError("输入目录里没有图片")
    rows = []
    tensors = []
    valid: list[Path] = []
    for path in paths:
        try:
            tensors.append(preprocess_image(path, package.preprocess))
            valid.append(path)
        except Exception as exc:  # noqa: BLE001 - recorded per image
            rows.append(
                {
                    "path": str(path),
                    "predicted_class": "",
                    "class_index": "",
                    "confidence": "",
                    "abstained": "",
                    "true_class": "",
                    "error": str(exc),
                }
            )
    for start in range(0, len(valid), batch_size):
        batch_tensors = torch.stack(tensors[start : start + batch_size])
        probs = package.probabilities(package.logits(batch_tensors))
        top, confidence, abstain = package.decide(probs)
        for path, idx, conf, ab in zip(
            valid[start : start + batch_size], top.tolist(), confidence.tolist(), abstain.tolist()
        ):
            rows.append(
                {
                    "path": str(path),
                    "predicted_class": "交人工" if ab else package.classes[idx],
                    "class_index": idx,
                    "confidence": round(float(conf), 6),
                    "abstained": bool(ab),
                    "true_class": "",
                    "error": "",
                }
            )
    return rows


def write_predictions(rows: list[dict], output: str | Path) -> Path:
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=FIELDS, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    return output
