from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

from braille.common.errors import DataError
from braille.common.paths import project_root, resolve_path


def compute_stats(
    frame: pd.DataFrame,
    size: list[int] | tuple[int, int],
    channels: int,
    root: Path | None = None,
) -> dict:
    """Mean/std of pixels over known training rows, resized to the statistical size."""
    root = root or project_root()
    height, width = int(size[0]), int(size[1])
    mode = "RGB" if channels == 3 else "L"
    rows = frame[(frame["split"] == "train") & (frame["label"] >= 0)]
    if rows.empty:
        raise DataError("训练集没有带已知类别的样本，无法计算统计量")
    total = np.zeros(channels, dtype=np.float64)
    total_sq = np.zeros(channels, dtype=np.float64)
    count = 0
    for path_text in rows["path"]:
        with Image.open(resolve_path(path_text, root)) as im:
            im = im.convert(mode)
            if im.size != (width, height):
                im = im.resize((width, height), Image.Resampling.BILINEAR)
            arr = np.asarray(im, dtype=np.float64).reshape(-1, channels) / 255.0
        total += arr.sum(axis=0)
        total_sq += (arr**2).sum(axis=0)
        count += arr.shape[0]
    if count == 0:
        raise DataError("统计像素数为 0")
    mean = total / count
    var = np.maximum(total_sq / count - mean**2, 0.0)
    std = np.sqrt(var)
    std = np.where(std < 1e-6, 1.0, std)
    return {
        "mean": [round(float(x), 6) for x in mean],
        "std": [round(float(x), 6) for x in std],
        "size": [height, width],
        "pixel_count": int(count),
    }
