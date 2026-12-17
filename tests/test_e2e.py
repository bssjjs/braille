import json
from pathlib import Path

from braille.data.prepare import prepare_dataset
from braille.evaluate.compare import compare_packages
from braille.evaluate.core import evaluate_package
from braille.explain import analyze_package
from braille.inference import collect_images, predict_paths, write_predictions
from braille.model_io.package import ModelPackage
from braille.training.runner import run_training


def test_one_command_tiny_flow(workspace, tmp_path, monkeypatch):
    meta = prepare_dataset("tiny", root=workspace.root)
    assert meta["counts"]["rows"] == 24

    packages = {}
    run_dirs = {}
    for model_name in ("mlp", "small_cnn"):
        result = run_training(
            "tiny",
            model_name,
            root=workspace.root,
            run_name=f"e2e-{model_name}",
            overrides={"epochs": 1, "device": "cpu", "num_workers": 0, "batch_size": 8},
            register_model=False,
        )
        packages[model_name] = Path(result["model_package"])
        run_dirs[model_name] = Path(result["run_dir"])
        assert (run_dirs[model_name] / "run.yaml").is_file()
        assert (packages[model_name] / "meta.yaml").is_file()
        assert (packages[model_name] / "model.pt").is_file()
        assert result["metrics"]["val_macro_f1"] >= 0
        assert result["calibration"]["fitted_on"] == "val"

    out = tmp_path / "reports" / "evaluate"
    evaluated = evaluate_package(
        packages["small_cnn"],
        workspace.snapshot_dir,
        "test",
        out,
        root=workspace.root,
        device="cpu",
        batch_size=8,
        n_boot=20,
    )
    assert evaluated["metrics"]["split"] == "test"
    assert evaluated["metrics"]["n_samples"] > 0
    assert (out / "predictions.csv").is_file()
    assert (out / "evaluate_test.json").is_file()
    assert (out / "curves.json").is_file()
    assert (out / "evaluate_test.md").is_file()
    assert (out / "confusion_matrix.png").is_file()
    saved = json.loads((out / "evaluate_test.json").read_text(encoding="utf-8"))
    assert saved["split"] == "test"
    assert saved["rejection"]["coverage"] <= 1.0

    compare_out = tmp_path / "reports" / "compare"
    compared = compare_packages(
        [packages["mlp"], packages["small_cnn"]],
        workspace.snapshot_dir,
        "val",
        output_dir=compare_out,
        root=workspace.root,
        device="cpu",
        batch_size=8,
    )
    assert len(compared["models"]) == 2
    assert compared["recommendation"]["model"] in {"mlp", "small_cnn"}
    assert (compare_out / "compare.json").is_file()
    assert (compare_out / "compare.md").is_file()

    loaded = ModelPackage.load(packages["small_cnn"], device="cpu")
    fake_bad = tmp_path / "bad.png"
    fake_bad.write_bytes(b"broken")
    rows = predict_paths(loaded, collect_images(workspace.images[0]), batch_size=4)
    rows += predict_paths(loaded, [workspace.images[0], fake_bad], batch_size=4)
    predictions_csv = write_predictions(rows, tmp_path / "predictions.csv")
    assert predictions_csv.is_file()
    assert any(row["error"] for row in rows)

    monkeypatch.setenv("BRAILLE_ROOT", str(workspace.root))
    explain_out = tmp_path / "reports" / "explain"
    report = analyze_package(
        packages["small_cnn"],
        workspace.snapshot_dir,
        explain_out,
        split="val",
        occlusion_samples=4,
        device="cpu",
        batch_size=8,
    )
    assert report["n_samples"] > 0
    assert (explain_out / "analysis.md").is_file()
    assert (explain_out / "analysis.json").is_file()
    assert (explain_out / "gradcam_index.csv").is_file()
    assert (explain_out / "errors.csv").is_file()
