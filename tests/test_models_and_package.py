from types import SimpleNamespace

import pytest
import torch
from PIL import Image

from braille.common.errors import ConfigError, InputError, ModelPackageError, SnapshotMismatch
from braille.common.yaml_io import dump_yaml
from braille.evaluate.core import check_package_matches_snapshot
from braille.inference import FIELDS, predict_paths, write_predictions
from braille.model_io.package import ModelPackage, write_model_package
from braille.model_io.preprocessing import resolve_preprocess
from braille.models import MODELS, build_model


def _model_cfg():
    return {
        "channels": 3,
        "input_size": [16, 16],
        "num_classes": 2,
        "params": {"width": 4},
    }


def _preprocess():
    return {
        "input_size": [16, 16],
        "channels": 3,
        "mean": [0.0, 0.0, 0.0],
        "std": [1.0, 1.0, 1.0],
        "normalization": "dataset",
        "resize": "bilinear",
        "layout": "HWC->CHW, /255",
    }


def _write_package(directory):
    model = build_model("small_cnn", _model_cfg())
    write_model_package(
        directory,
        model=model,
        model_name="small_cnn",
        model_config=_model_cfg(),
        preprocess=_preprocess(),
        classes=["a", "b"],
        dataset_name="tiny",
        snapshot_fingerprint="fp1234567890",
        training={"epochs": 1},
        calibration={"temperature": 1.2, "reject_threshold": 0.9},
    )
    return directory


def test_registry_builds_all_models_and_rejects_unknown():
    assert {"mlp", "small_cnn", "resnet18"} <= set(MODELS.names())
    for name in ("mlp", "small_cnn"):
        cfg = {
            "channels": 3,
            "input_size": [16, 16],
            "num_classes": 2,
            "params": {"hidden": 8, "dropout": 0.0} if name == "mlp" else {"width": 4},
        }
        out = build_model(name, cfg)(torch.randn(2, 3, 16, 16))
        assert tuple(out.shape) == (2, 2)
    resnet = build_model(
        "resnet18",
        {"channels": 3, "input_size": [32, 32], "num_classes": 2, "params": {"pretrained": False}},
    )
    resnet.eval()
    assert tuple(resnet(torch.randn(2, 3, 32, 32)).shape) == (2, 2)
    with pytest.raises(ConfigError) as excinfo:
        build_model("bogus", _model_cfg())
    assert "未在模型注册表注册" in str(excinfo.value)


def test_package_roundtrip_probabilities_and_reject(tmp_path):
    pkg = ModelPackage.load(_write_package(tmp_path / "pkg"), device="cpu")
    assert pkg.classes == ["a", "b"]
    assert pkg.temperature == 1.2
    assert pkg.reject_threshold == 0.9
    logits = pkg.logits(torch.randn(3, 3, 16, 16))
    probs = pkg.probabilities(logits)
    assert probs.shape == (3, 2)
    assert torch.allclose(probs.sum(dim=1), torch.ones(3), atol=1e-5)
    top, confidence, abstain = pkg.decide(torch.tensor([[0.2, 0.8], [0.95, 0.05]]))
    assert top.tolist() == [1, 0]
    assert confidence.tolist() == pytest.approx([0.8, 0.95])
    assert abstain.tolist() == [True, False]


def test_package_matches_snapshot_and_reports_mismatch(tmp_path):
    pkg = ModelPackage.load(_write_package(tmp_path / "pkg"), device="cpu")
    ok = SimpleNamespace(dataset_name="tiny", fingerprint="fp1234567890", classes=["a", "b"])
    check_package_matches_snapshot(pkg, ok)
    bad = SimpleNamespace(dataset_name="tiny", fingerprint="other", classes=["a", "b"])
    with pytest.raises(SnapshotMismatch) as excinfo:
        check_package_matches_snapshot(pkg, bad)
    assert "快照指纹" in str(excinfo.value)
    bad_classes = SimpleNamespace(dataset_name="tiny", fingerprint="fp1234567890", classes=["a"])
    with pytest.raises(SnapshotMismatch) as excinfo:
        check_package_matches_snapshot(pkg, bad_classes)
    assert "类别表" in str(excinfo.value)
    bad_pkg = ModelPackage.load(_write_package(tmp_path / "pkg2"), device="cpu")
    assert bad_pkg.classes == ["a", "b"]


def test_corrupt_meta_is_rejected(tmp_path):
    directory = tmp_path / "broken"
    directory.mkdir()
    (directory / "model.pt").write_bytes(b"")
    dump_yaml(directory / "meta.yaml", {"format_version": 99})
    with pytest.raises(ModelPackageError) as excinfo:
        ModelPackage.load(directory, device="cpu")
    assert "格式版本" in str(excinfo.value)


def test_inference_error_rows_are_explicit(tmp_path):
    pkg = ModelPackage.load(_write_package(tmp_path / "pkg"), device="cpu")
    good = tmp_path / "good.png"
    Image.new("RGB", (16, 16), (255, 255, 255)).save(good)
    bad = tmp_path / "bad.png"
    bad.write_bytes(b"not an image")
    rows = predict_paths(pkg, [good, bad], batch_size=4)
    by_path = {row["path"]: row for row in rows}
    assert by_path[str(good)]["error"] == ""
    assert by_path[str(good)]["predicted_class"] in {"a", "b", "交人工"}
    assert "无法读取图片" in by_path[str(bad)]["error"]
    output = write_predictions(rows, tmp_path / "predictions.csv")
    lines = output.read_text(encoding="utf-8").splitlines()
    assert lines[0] == ",".join(FIELDS)
    assert len(lines) == 3
    with pytest.raises(InputError):
        predict_paths(pkg, [], batch_size=4)


def test_preprocess_rejects_declared_channel_mismatch():
    snapshot = SimpleNamespace(
        meta={"channels": 3, "stats": {"mean": [0.5, 0.5, 0.5], "std": [0.25, 0.25, 0.25]}}
    )
    spec = resolve_preprocess(
        {"channels": 3, "input_size": [8, 8], "normalization": "dataset"}, snapshot
    )
    assert spec["channels"] == 3
    assert spec["mean"] == [0.5, 0.5, 0.5]
    with pytest.raises(ConfigError) as excinfo:
        resolve_preprocess(
            {"channels": 1, "input_size": [8, 8], "normalization": "dataset"}, snapshot
        )
    assert "输入规格不一致" in str(excinfo.value)


def test_package_load_does_not_download_pretrained_weights(tmp_path, monkeypatch):
    config = {
        "channels": 3,
        "input_size": [32, 32],
        "num_classes": 2,
        "params": {"pretrained": False},
    }
    write_model_package(
        tmp_path / "pkg",
        model=build_model("resnet18", config),
        model_name="resnet18",
        model_config={**config, "params": {"pretrained": True}},
        preprocess=_preprocess(),
        classes=["a", "b"],
        dataset_name="tiny",
        snapshot_fingerprint="fp1234567890",
        training={"epochs": 1},
    )

    import braille.models.zoo.resnet18 as resnet_module

    original = resnet_module.resnet18

    def no_weights(*args, **kwargs):
        assert kwargs.get("weights") is None
        return original(*args, weights=None)

    monkeypatch.setattr(resnet_module, "resnet18", no_weights)
    pkg = ModelPackage.load(tmp_path / "pkg", device="cpu")
    assert pkg.meta["model"]["config"]["params"]["pretrained"] is True
