from dataclasses import dataclass
from pathlib import Path

import pandas as pd

from braille.common.errors import SnapshotError, SnapshotIntegrityError, SnapshotMismatch
from braille.common.hashing import FINGERPRINT_COLUMNS, sha256_file, table_fingerprint
from braille.common.paths import display_path, project_root, resolve_path
from braille.common.yaml_io import load_yaml


@dataclass
class Snapshot:
    directory: Path
    meta: dict
    frame: pd.DataFrame
    classes: list[str]
    root: Path

    @property
    def fingerprint(self) -> str:
        return self.meta["fingerprint"]

    @property
    def dataset_name(self) -> str:
        return self.meta["dataset"]

    def rows(self, split: str | None = None, known_only: bool = False) -> pd.DataFrame:
        frame = self.frame
        if split is not None:
            frame = frame[frame["split"] == split]
        if known_only:
            frame = frame[frame["label"] >= 0]
        return frame.reset_index(drop=True)

    def image_path(self, path_text: str) -> Path:
        return resolve_path(path_text, self.root)


def snapshot_dir(dataset: str, root: Path | None = None) -> Path:
    root = root or project_root()
    return root / "data" / "processed" / dataset


def load_snapshot(
    directory: str | Path, root: Path | None = None, verify_files: bool = True
) -> Snapshot:
    root = root or project_root()
    directory = Path(directory)
    if not (directory / "snapshot.yaml").is_file():
        raise SnapshotError(f"{display_path(directory, root)}: 不是快照目录（缺少 snapshot.yaml）")
    meta = load_yaml(directory / "snapshot.yaml", root=root)
    if not isinstance(meta, dict):
        raise SnapshotError(f"{display_path(directory / 'snapshot.yaml', root)}: 需要映射")
    index_path = directory / "index.csv"
    if not index_path.is_file():
        raise SnapshotIntegrityError(f"{display_path(index_path, root)}: 缺少标准表 index.csv")
    try:
        frame = pd.read_csv(
            index_path,
            dtype={"path": str, "class_name": str, "content_hash": str, "split": str},
            keep_default_na=False,
        )
    except Exception as exc:  # noqa: BLE001
        raise SnapshotError(f"{display_path(index_path, root)}: 读取失败: {exc}") from exc
    missing = [c for c in FINGERPRINT_COLUMNS if c not in frame.columns]
    if missing:
        raise SnapshotIntegrityError(f"{display_path(index_path, root)}: 缺少列 {missing}")
    frame["label"] = pd.to_numeric(frame["label"], errors="coerce").fillna(-1).astype(int)
    classes = list(meta.get("classes") or [])
    actual = table_fingerprint(frame)
    expected = meta.get("fingerprint", "")
    if actual != expected:
        raise SnapshotIntegrityError(
            f"{display_path(index_path, root)}: 表指纹不符（快照 {expected[:12]}…，"
            f"当前 {actual[:12]}…）"
        )
    mapping = {name: i for i, name in enumerate(classes)}
    expected_labels = frame["class_name"].map(mapping).fillna(-1).astype(int)
    wrong = frame[frame["label"] != expected_labels]
    if len(wrong):
        raise SnapshotIntegrityError(
            f"{display_path(index_path, root)}: 有 {len(wrong)} 行的 label 与类别表不一致"
        )
    if verify_files:
        mismatches = []
        for row in frame.itertuples(index=False):
            path = resolve_path(row.path, root)
            if not path.is_file():
                mismatches.append(f"{display_path(path, root)}: 文件不存在")
                continue
            actual_hash = sha256_file(path)
            if actual_hash != row.content_hash:
                mismatches.append(
                    f"{display_path(path, root)}: 内容哈希不符（快照 {row.content_hash[:12]}…，"
                    f"当前 {actual_hash[:12]}…）"
                )
            if len(mismatches) >= 5:
                break
        if mismatches:
            raise SnapshotIntegrityError(
                "快照文件与 index.csv 不一致（可能图像被修改/删除），请重新 prepare:\n  "
                + "\n  ".join(mismatches)
            )
    return Snapshot(directory=directory, meta=meta, frame=frame, classes=classes, root=root)


def assert_same_snapshot(left: Snapshot, right: Snapshot, what: str) -> None:
    if left.fingerprint != right.fingerprint:
        raise SnapshotMismatch(
            f"{what}: 快照指纹不同（{left.fingerprint[:12]}… vs {right.fingerprint[:12]}…），"
            "不能放在一起比较"
        )
