import shutil

import pandas as pd
import pytest
import yaml

from braille.common.errors import DataError, SnapshotError
from braille.data.prepare import prepare_dataset
from braille.data.snapshot import load_snapshot
from braille.data.table import assign_split


def test_prepare_snapshot_is_deterministic_and_loads(workspace):
    meta = prepare_dataset("tiny", root=workspace.root)
    first = meta["fingerprint"]
    assert meta["counts"]["rows"] == 24
    assert all(meta["counts"]["rows_by_split"][s] > 0 for s in ("train", "val", "test"))
    assert meta["counts"]["known_rows"] == 24
    checks = yaml.safe_load((workspace.snapshot_dir / "checks.yaml").read_text(encoding="utf-8"))
    names = {r["name"] for r in checks["reports"]}
    assert names == {"readable", "class_known", "duplicate", "balance", "split_coverage"}
    assert all(r["level"] in {"ok", "warning"} for r in checks["reports"])

    snapshot = load_snapshot(workspace.snapshot_dir, root=workspace.root)
    assert snapshot.fingerprint == first
    assert snapshot.classes == workspace.classes
    assert len(snapshot.rows(split="test", known_only=True)) > 0
    assert (workspace.snapshot_dir / "index.csv").is_file()
    assert (workspace.snapshot_dir / "snapshot.yaml").is_file()

    again = prepare_dataset("tiny", root=workspace.root)
    assert again["fingerprint"] == first


def test_duplicate_across_classes_is_an_error(workspace):
    source = workspace.root / "data" / "raw" / "tiny" / "dots_1" / "dots_1_0.png"
    target = workspace.root / "data" / "raw" / "tiny" / "dots_2" / "copy.png"
    shutil.copyfile(source, target)
    with pytest.raises(SnapshotError) as excinfo:
        prepare_dataset("tiny", root=workspace.root)
    assert "duplicate" in str(excinfo.value)
    checks = yaml.safe_load((workspace.snapshot_dir / "checks.yaml").read_text(encoding="utf-8"))
    duplicate_report = next(r for r in checks["reports"] if r["name"] == "duplicate")
    assert duplicate_report["level"] == "error"


def test_unreadable_image_is_an_error(workspace):
    bad = workspace.root / "data" / "raw" / "tiny" / "dots_1" / "broken.png"
    bad.write_bytes(b"not a png")
    with pytest.raises(SnapshotError) as excinfo:
        prepare_dataset("tiny", root=workspace.root)
    assert "readable" in str(excinfo.value)


def test_balance_violation_is_reported_as_warning(workspace_factory):
    workspace = workspace_factory(balance_min_count=5)
    meta = prepare_dataset("tiny", root=workspace.root)
    balance = next(c for c in meta["checks"] if c["name"] == "balance")
    assert balance["level"] == "warning"
    assert "低于阈值 5" in balance["summary"]


def test_excluded_rows_are_reported_not_silently_dropped(workspace_factory):
    excluded = "data/raw/tiny/dots_1/dots_1_0.png"
    workspace = workspace_factory(exclude={excluded: "label 存疑"})
    meta = prepare_dataset("tiny", root=workspace.root)
    assert meta["counts"]["excluded_rows"] == 1
    assert meta["counts"]["rows"] == 23
    index = pd.read_csv(workspace.snapshot_dir / "index.csv")
    assert excluded not in set(index["path"])
    dropped = pd.read_csv(workspace.snapshot_dir / "dropped.csv")
    assert dropped.loc[0, "path"] == excluded
    assert dropped.loc[0, "reason"] == "label 存疑"


def test_predefined_split_and_unknown_split():
    frame = pd.DataFrame(
        {
            "path": ["a", "b", "c"],
            "class_name": ["x", "x", "x"],
            "label": [0, 0, 0],
            "source_split": ["train", "valid", "test"],
        }
    )
    result = assign_split(frame, {"method": "predefined", "rename": {"valid": "val"}}, 42)
    assert result.tolist() == ["train", "val", "test"]
    with pytest.raises(DataError):
        assign_split(
            frame.assign(source_split=["mystery", "train", "test"]),
            {"method": "predefined"},
            42,
        )
