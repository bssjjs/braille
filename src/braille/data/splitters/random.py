import numpy as np
import pandas as pd

from braille.common.errors import DataError
from braille.data.splitters import SPLITTERS

RATIO_KEYS = {"train", "val", "test"}


def _ratios(config: dict) -> dict:
    ratios = config.get("ratios")
    if not isinstance(ratios, dict) or set(ratios) != RATIO_KEYS:
        raise DataError("随机划分需要 split.ratios 包含 train/val/test 三项")
    total = sum(float(v) for v in ratios.values())
    if total <= 0 or any(float(v) < 0 for v in ratios.values()):
        raise DataError("split.ratios 必须是非负数且和大于 0")
    return {k: float(v) / total for k, v in ratios.items()}


def _cut_points(ratios: dict, n: int) -> tuple[int, int]:
    n_train = int(round(n * ratios["train"]))
    n_val = int(round(n * ratios["val"]))
    n_train = min(max(n_train, 0), n)
    n_val = min(max(n_val, 0), n - n_train)
    return n_train, n_val


@SPLITTERS.register("random")
def random_split(frame: pd.DataFrame, config: dict, seed: int) -> pd.Series:
    ratios = _ratios(config)
    rng = np.random.default_rng(seed)
    order = rng.permutation(len(frame))
    n_train, n_val = _cut_points(ratios, len(frame))
    labels = np.empty(len(frame), dtype=object)
    labels[order[:n_train]] = "train"
    labels[order[n_train : n_train + n_val]] = "val"
    labels[order[n_train + n_val :]] = "test"
    return pd.Series(labels, index=frame.index, name="split")
