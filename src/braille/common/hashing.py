import hashlib
from pathlib import Path

import pandas as pd

FINGERPRINT_COLUMNS = ("path", "class_name", "label", "content_hash", "split")


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def table_fingerprint(frame: pd.DataFrame) -> str:
    missing = [c for c in FINGERPRINT_COLUMNS if c not in frame.columns]
    if missing:
        raise ValueError(f"表缺少指纹列: {missing}")
    h = hashlib.sha256()
    for row in frame.sort_values("path", kind="stable")[list(FINGERPRINT_COLUMNS)].itertuples(
        index=False
    ):
        h.update("\x1f".join(str(v) for v in row).encode("utf-8"))
        h.update(b"\n")
    return h.hexdigest()
