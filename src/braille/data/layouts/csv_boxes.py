import logging
import math
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pandas as pd
from PIL import Image

from braille.common.errors import DataError
from braille.common.paths import display_path
from braille.data.layouts import LAYOUTS, LayoutContext

log = logging.getLogger(__name__)
IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".bmp"}
SPLITS = {"train", "val", "test"}


def dots_name(label: int) -> str:
    if not 1 <= label <= 63:
        raise DataError(f"点型标签超出 1..63: {label}")
    return "dots_" + "".join(str(i + 1) for i in range(6) if (label >> i) & 1)


def _parse_csv(path: Path) -> list[tuple[float, float, float, float, int]]:
    rows = []
    if not path.is_file():
        return rows
    for lineno, line in enumerate(path.read_text(encoding="utf-8-sig").splitlines(), 1):
        if not line.strip():
            continue
        parts = line.strip().split(";")
        if len(parts) != 5:
            raise DataError(f"{path}:{lineno}: CSV 行应为 5 列，得到 {len(parts)} 列")
        try:
            left, top, right, bottom = (float(x) for x in parts[:4])
            label = int(parts[4])
        except ValueError as exc:
            raise DataError(f"{path}:{lineno}: 数值解析失败: {exc}") from exc
        if not (0.0 <= left < right <= 1.0 and 0.0 <= top < bottom <= 1.0):
            raise DataError(f"{path}:{lineno}: 边界框坐标非法: {line}")
        rows.append((left, top, right, bottom, label))
    return rows


def _crop_page(page: Path, image_rel: str, split: str, out_root: Path, root: Path) -> list[dict]:
    csv_path = page.with_suffix(".csv")
    boxes = _parse_csv(csv_path)
    if not boxes:
        return []
    out_dir = out_root / "images" / split / Path(image_rel).with_suffix("")
    out_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    with Image.open(page) as im:
        im = im.convert("RGB")
        width, height = im.size
        if width < 2 or height < 2:
            raise DataError(f"原图尺寸异常: {page} {width}x{height}")
        for index, (left, top, right, bottom, label) in enumerate(boxes):
            x0 = max(0, min(width - 1, int(math.floor(left * width))))
            y0 = max(0, min(height - 1, int(math.floor(top * height))))
            x1 = max(x0 + 1, min(width, int(math.ceil(right * width))))
            y1 = max(y0 + 1, min(height, int(math.ceil(bottom * height))))
            if x1 <= x0 or y1 <= y0:
                raise DataError(f"{csv_path}: 第 {index + 1} 个框裁剪后为空")
            crop = im.crop((x0, y0, x1, y1))
            out_path = out_dir / f"{index:05d}.png"
            crop.save(out_path, format="PNG")
            rows.append(
                {
                    "path": display_path(out_path, root),
                    "class_name": dots_name(label),
                    "source_split": split,
                    "source_page": display_path(page, root),
                }
            )
    return rows


@LAYOUTS.register("csv_boxes")
def scan_csv_boxes(root: Path, options: dict, ctx: LayoutContext) -> pd.DataFrame:
    splits = options.get("splits")
    if not isinstance(splits, dict) or not splits:
        raise DataError("csv_boxes 布局需要 layout.splits 映射")
    tasks = []
    seen_pages: set[Path] = set()
    for split, list_files in splits.items():
        if split not in SPLITS:
            raise DataError(f"csv_boxes 布局的分 split 只能是 {sorted(SPLITS)}，得到 {split!r}")
        if not isinstance(list_files, list):
            raise DataError(f"layout.splits.{split} 需要列表文件列表")
        for list_name in list_files:
            list_path = (root / list_name).resolve()
            if not list_path.is_file():
                raise DataError(f"划分列表文件不存在: {display_path(list_path, ctx.project_root)}")
            for lineno, line in enumerate(
                list_path.read_text(encoding="utf-8-sig").splitlines(), 1
            ):
                line = line.strip().replace("\\", "/")
                if not line:
                    continue
                page = (list_path.parent / line).resolve()
                if page in seen_pages:
                    raise DataError(
                        f"{display_path(list_path, ctx.project_root)}:{lineno}: "
                        f"原图在多个 split 中出现: {line}"
                    )
                seen_pages.add(page)
                if not page.is_file():
                    raise DataError(
                        f"{display_path(list_path, ctx.project_root)}:{lineno}: 原图不存在: {line}"
                    )
                if page.suffix.lower() not in IMAGE_EXTS:
                    raise DataError(f"不支持的图片扩展名: {page.name}")
                image_rel = page.relative_to(root.resolve()).as_posix()
                tasks.append((page, image_rel, split))
    out_root = ctx.output_dir
    (out_root / "images").mkdir(parents=True, exist_ok=True)
    workers = min(8, max(1, (len(tasks) // 20) or 1))
    rows: list[dict] = []
    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures = [
            pool.submit(_crop_page, page, image_rel, split, out_root, ctx.project_root)
            for page, image_rel, split in tasks
        ]
        for done, fut in enumerate(futures, 1):
            rows.extend(fut.result())
            if done % 50 == 0:
                log.info("已处理 %d/%d 页，累计 %d 个单元", done, len(tasks), len(rows))
    if not rows:
        raise DataError("csv_boxes 布局没有解析出任何单元")
    return pd.DataFrame(rows)
