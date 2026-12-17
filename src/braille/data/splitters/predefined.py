import pandas as pd

from braille.common.errors import DataError
from braille.data.splitters import SPLITTERS

SPLITS = {"train", "val", "test"}


@SPLITTERS.register("predefined")
def predefined(frame: pd.DataFrame, config: dict, seed: int) -> pd.Series:
    del seed
    if "source_split" not in frame.columns:
        raise DataError("predefined 划分需要布局提供 source_split 列")
    rename = config.get("rename") or {}
    if not isinstance(rename, dict):
        raise DataError("split.rename 需要映射")
    values = frame["source_split"].astype(str).str.lower().replace(rename)
    unknown = sorted(set(values) - SPLITS)
    if unknown:
        raise DataError(f"预定义划分出现未知 split: {unknown}")
    if values.isna().any():
        raise DataError("预定义划分存在空 split")
    return values.rename("split")
