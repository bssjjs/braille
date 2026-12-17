"""Read each image once: hash, readability, dimensions and mode."""

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pandas as pd
from PIL import Image

from braille.common.hashing import sha256_file
from braille.common.paths import project_root, resolve_path


def _inspect(path_text: str, root: Path) -> dict:
    path = resolve_path(path_text, root)
    row = {
        "path": path_text,
        "readable": False,
        "width": 0,
        "height": 0,
        "mode": "",
        "channels": 0,
        "file_size": 0,
        "content_hash": "",
        "error": "",
    }
    try:
        row["file_size"] = path.stat().st_size
        row["content_hash"] = sha256_file(path)
        with Image.open(path) as im:
            im.load()
            row["width"], row["height"] = im.size
            row["mode"] = im.mode
            row["channels"] = len(im.getbands())
            row["readable"] = row["width"] > 0 and row["height"] > 0
    except Exception as exc:  # noqa: BLE001 - report any unreadable file, never crash
        row["error"] = f"{type(exc).__name__}: {exc}"
    return row


def build_image_info(paths: list[str], root: Path | None = None, workers: int = 8) -> pd.DataFrame:
    root = root or project_root()
    if workers > 1 and len(paths) > 50:
        with ThreadPoolExecutor(max_workers=min(workers, 16)) as pool:
            rows = list(pool.map(lambda p: _inspect(p, root), paths))
    else:
        rows = [_inspect(p, root) for p in paths]
    return pd.DataFrame(
        rows,
        columns=[
            "path",
            "readable",
            "width",
            "height",
            "mode",
            "channels",
            "file_size",
            "content_hash",
            "error",
        ],
    )
