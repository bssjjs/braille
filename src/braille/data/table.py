from typing import Any

import pandas as pd

from braille.common.errors import DataError

UNKNOWN_LABEL = -1


def standardize(raw: pd.DataFrame, classes: list[str]) -> pd.DataFrame:
    """Turn layout output into the standard table (before split assignment)."""
    if "path" not in raw.columns or "class_name" not in raw.columns:
        raise DataError("布局输出缺少 path/class_name 列")
    mapping = {name: i for i, name in enumerate(classes)}
    out = pd.DataFrame(
        {
            "path": raw["path"].astype(str).str.replace("\\", "/", regex=False),
            "class_name": raw["class_name"].astype(str),
        }
    )
    out["label"] = out["class_name"].map(mapping).fillna(UNKNOWN_LABEL).astype(int)
    cols = ["path", "class_name", "label"]
    if "source_split" in raw.columns:
        out["source_split"] = raw["source_split"].astype(str)
        cols.append("source_split")
    out = out[cols]
    dup = out["path"][out["path"].duplicated()].tolist()
    if dup:
        raise DataError(f"标准表里同一个路径出现多次: {dup[:3]}")
    return out.sort_values("path", kind="stable").reset_index(drop=True)


def apply_exclude(
    frame: pd.DataFrame, exclude: dict[str, str]
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Check-only reporting stays in checks; exclusion is a separate explicit step."""
    if not exclude:
        return frame.copy(), frame.iloc[0:0].copy()
    dropped_mask = frame["path"].isin(exclude.keys())
    dropped = frame[dropped_mask].copy()
    dropped["reason"] = dropped["path"].map(exclude)
    return frame[~dropped_mask].reset_index(drop=True), dropped.reset_index(drop=True)


def assign_split(frame: pd.DataFrame, config: dict, seed: int) -> pd.Series:
    from braille.data.splitters import get_splitter

    method = config["method"]
    try:
        fn = get_splitter(method)
    except KeyError as exc:
        raise DataError(str(exc)) from exc
    return fn(frame, config, seed)


def coerce_label(value: Any) -> int:
    try:
        return int(value)
    except (TypeError, ValueError):
        return UNKNOWN_LABEL
