import logging
from pathlib import Path

import pandas as pd

from braille import __version__
from braille.common.errors import SnapshotError
from braille.common.hashing import table_fingerprint
from braille.common.paths import display_path, project_root
from braille.common.yaml_io import dump_yaml
from braille.data.checks import CheckContext, run_checks
from braille.data.config import load_dataset_config
from braille.data.image_info import build_image_info
from braille.data.layouts import LayoutContext, get_layout
from braille.data.stats import compute_stats
from braille.data.table import apply_exclude, assign_split, standardize

log = logging.getLogger(__name__)


def prepare_dataset(
    dataset: str | Path,
    root: Path | None = None,
    out_dir: Path | None = None,
) -> dict:
    root = root or project_root()
    config = load_dataset_config(dataset, root)
    out = Path(out_dir) if out_dir else root / "data" / "processed" / config.name
    out.mkdir(parents=True, exist_ok=True)
    layout = get_layout(config.layout["method"])
    ctx = LayoutContext(
        dataset_root=config.root,
        project_root=root,
        output_dir=out,
        channels=config.channels,
    )
    log.info("扫描布局 %s（根目录 %s）", config.layout["method"], config.relative_root)
    raw = layout(config.root, config.layout, ctx)
    frame = standardize(raw, config.classes)
    seed = int(config.split.get("seed", 42))
    frame["split"] = assign_split(frame, config.split, seed).to_numpy()
    frame, dropped = apply_exclude(frame, config.exclude)
    log.info("共 %d 行，剔除 %d 行，读取图片信息…", len(frame), len(dropped))
    info = build_image_info(frame["path"].tolist(), root)
    frame = frame.merge(
        info[["path", "readable", "width", "height", "mode", "channels", "content_hash", "error"]],
        on="path",
        how="left",
    )
    content_cols = ["path", "class_name", "label", "split", "content_hash"]
    if "source_split" in frame.columns:
        content_cols.append("source_split")
    final = frame[content_cols].sort_values("path", kind="stable").reset_index(drop=True)
    fingerprint = table_fingerprint(final)
    reports = run_checks(
        final, config.checks, CheckContext(info=info, classes=config.classes, source=config.source)
    )
    report_doc = {
        "dataset": config.name,
        "config_fingerprint": config.config_fingerprint,
        "fingerprint": fingerprint,
        "reports": [r.to_dict() for r in reports],
    }
    dump_yaml(out / "checks.yaml", report_doc)
    if len(dropped):
        dropped.to_csv(out / "dropped.csv", index=False, lineterminator="\n")
    elif (out / "dropped.csv").exists():
        (out / "dropped.csv").unlink()
    failed = [r for r in reports if r.level == "error"]
    if failed:
        messages = "; ".join(f"{r.name}: {r.summary}" for r in failed)
        raise SnapshotError(
            f"数据检查发现错误（报告已写入 {display_path(out / 'checks.yaml', root)}）: {messages}"
        )
    log.info("计算训练集图像统计量…")
    stats = compute_stats(final, config.stats["size"], config.channels, root)
    final.to_csv(out / "index.csv", index=False, lineterminator="\n")
    split_counts = {s: int((final["split"] == s).sum()) for s in ("train", "val", "test")}
    meta = {
        "format_version": 1,
        "dataset": config.name,
        "source_root": config.relative_root,
        "layout_method": config.layout["method"],
        "split_method": config.split["method"],
        "config_fingerprint": config.config_fingerprint,
        "fingerprint": fingerprint,
        "classes": config.classes,
        "channels": config.channels,
        "stats": stats,
        "counts": {
            "rows": int(len(final)),
            "known_rows": int((final["label"] >= 0).sum()),
            "unknown_rows": int((final["label"] < 0).sum()),
            "excluded_rows": int(len(dropped)),
            "rows_by_split": split_counts,
        },
        "checks": [{"name": r.name, "level": r.level, "summary": r.summary} for r in reports],
        "tool_version": __version__,
        "index_file": "index.csv",
    }
    dump_yaml(out / "snapshot.yaml", meta)
    log.info("快照写入 %s，指纹 %s", display_path(out, root), fingerprint[:16])
    return meta


__all__ = ["prepare_dataset", "pd"]
