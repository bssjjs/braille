"""One place where preprocessing is derived: model declaration x data statistics."""

from pathlib import Path

import numpy as np
import torch
from PIL import Image

from braille.common.errors import ConfigError, InputError, ModelPackageError
from braille.common.paths import resolve_path

IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]


def resolve_preprocess(model_config: dict, snapshot) -> dict:
    """Preprocessing spec declared by model manifest combined with snapshot stats."""
    channels = int(model_config["channels"])
    if channels != int(snapshot.meta["channels"]):
        raise ConfigError(
            f"模型声明 channels={channels}，但数据快照是 channels={snapshot.meta['channels']}；"
            "输入规格不一致"
        )
    size = [int(x) for x in model_config["input_size"]]
    normalization = model_config.get("normalization", "dataset")
    if normalization == "dataset":
        stats = snapshot.meta.get("stats") or {}
        mean = list(stats.get("mean") or [])
        std = list(stats.get("std") or [])
        if len(mean) != channels or len(std) != channels:
            raise ConfigError("快照统计量的通道数与模型声明不一致")
    elif normalization == "imagenet":
        if channels != 3:
            raise ConfigError("imagenet 归一化只支持 3 通道")
        mean, std = list(IMAGENET_MEAN), list(IMAGENET_STD)
    else:
        raise ConfigError(f"未知归一化方式: {normalization!r}")
    return {
        "input_size": size,
        "channels": channels,
        "mean": [round(float(x), 6) for x in mean],
        "std": [round(float(x), 6) for x in std],
        "normalization": normalization,
        "resize": "bilinear",
        "layout": "HWC->CHW, /255",
    }


def open_image(path: Path, channels: int, *, strict_channels: bool = False) -> Image.Image:
    path = Path(path)
    try:
        im = Image.open(path)
        im.load()
    except Exception as exc:  # noqa: BLE001
        raise InputError(f"{path}: 无法读取图片: {type(exc).__name__}: {exc}") from exc
    bands = len(im.getbands())
    if strict_channels and bands != channels:
        raise InputError(f"{path}: 通道数不符（期望 {channels}，得到 {bands}，mode={im.mode}）")
    if im.mode != ("RGB" if channels == 3 else "L"):
        im = im.convert("RGB" if channels == 3 else "L")
    return im


def to_tensor(image: Image.Image, spec: dict) -> torch.Tensor:
    height, width = int(spec["input_size"][0]), int(spec["input_size"][1])
    if image.size != (width, height):
        image = image.resize((width, height), Image.Resampling.BILINEAR)
    arr = np.asarray(image, dtype=np.float32)
    if arr.ndim == 2:
        arr = arr[..., None]
    arr = arr / 255.0
    mean = np.asarray(spec["mean"], dtype=np.float32)
    std = np.asarray(spec["std"], dtype=np.float32)
    arr = (arr - mean) / std
    arr = np.transpose(arr, (2, 0, 1))
    return torch.from_numpy(np.ascontiguousarray(arr))


def preprocess_image(path: Path, spec: dict, *, strict_channels: bool = True) -> torch.Tensor:
    image = open_image(path, int(spec["channels"]), strict_channels=strict_channels)
    return to_tensor(image, spec)


def load_batch(paths: list[str | Path], spec: dict, root: Path | None = None) -> torch.Tensor:
    tensors = []
    for p in paths:
        path = resolve_path(p, root) if not isinstance(p, Path) else p
        tensors.append(preprocess_image(path, spec, strict_channels=True))
    if not tensors:
        raise InputError("图片批次为空")
    return torch.stack(tensors)


__all__ = [
    "IMAGENET_MEAN",
    "IMAGENET_STD",
    "ModelPackageError",
    "load_batch",
    "open_image",
    "preprocess_image",
    "resolve_preprocess",
    "to_tensor",
]
