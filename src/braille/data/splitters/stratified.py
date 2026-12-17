import numpy as np
import pandas as pd

from braille.common.errors import DataError
from braille.data.splitters import SPLITTERS
from braille.data.splitters.random import _cut_points, _ratios


@SPLITTERS.register("stratified")
def stratified_split(frame: pd.DataFrame, config: dict, seed: int) -> pd.Series:
    ratios = _ratios(config)
    rng = np.random.default_rng(seed)
    out = pd.Series(index=frame.index, dtype=object)
    for _, group in frame.groupby("class_name", sort=True):
        order = rng.permutation(group.index.to_numpy())
        n_train, n_val = _cut_points(ratios, len(order))
        out.loc[order[:n_train]] = "train"
        out.loc[order[n_train : n_train + n_val]] = "val"
        out.loc[order[n_train + n_val :]] = "test"
    if out.isna().any():
        raise DataError("分层划分出现未分配的行")
    return out.rename("split")
