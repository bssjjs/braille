from pathlib import Path

import pandas as pd

from braille.common.config import expect_str
from braille.common.errors import DataError
from braille.common.paths import display_path
from braille.data.layouts import LAYOUTS, LayoutContext

IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".bmp"}


@LAYOUTS.register("filename")
def scan_filename(root: Path, options: dict, ctx: LayoutContext) -> pd.DataFrame:
    separator = expect_str(options.get("separator", "_"), "dataset", "layout.separator")
    if not separator:
        raise DataError("filename 布局的 separator 不能为空")
    rows = []
    for path in sorted(root.rglob("*")):
        if not path.is_file() or path.suffix.lower() not in IMAGE_EXTS:
            continue
        class_name = path.stem.split(separator)[0]
        if not class_name:
            raise DataError(f"无法从文件名取类别: {display_path(path, ctx.project_root)}")
        rows.append({"path": display_path(path, ctx.project_root), "class_name": class_name})
    if not rows:
        raise DataError(f"filename 布局在 {root} 下没有找到图片")
    return pd.DataFrame(rows)
