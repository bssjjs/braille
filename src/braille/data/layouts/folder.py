from pathlib import Path

import pandas as pd

from braille.common.errors import DataError
from braille.common.paths import display_path
from braille.data.layouts import LAYOUTS, LayoutContext

IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".bmp"}


@LAYOUTS.register("folder")
def scan_folder(root: Path, options: dict, ctx: LayoutContext) -> pd.DataFrame:
    rows = []
    for path in sorted(root.rglob("*")):
        if not path.is_file() or path.suffix.lower() not in IMAGE_EXTS:
            continue
        rel = path.relative_to(root)
        if len(rel.parts) < 2:
            raise DataError(
                f"folder 布局要求图片位于类别子目录中: {display_path(path, ctx.project_root)}"
            )
        rows.append(
            {
                "path": display_path(path, ctx.project_root),
                "class_name": rel.parts[0],
            }
        )
    if not rows:
        raise DataError(f"folder 布局在 {root} 下没有找到图片")
    return pd.DataFrame(rows)
