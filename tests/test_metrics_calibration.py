import numpy as np

from braille.evaluate.calibration import (
    coverage_accuracy_curve,
    ece,
    fit_calibration,
    select_reject_threshold,
)
from braille.evaluate.metrics import compute_metrics


def test_compute_metrics_reports_all_views():
    y_true = np.array([0, 0, 1, 1, 2, 2])
    y_pred = np.array([0, 1, 1, 1, 2, 0])
    probs = np.array(
        [
            [0.8, 0.1, 0.1],
            [0.2, 0.5, 0.3],
            [0.1, 0.8, 0.1],
            [0.1, 0.6, 0.3],
            [0.1, 0.1, 0.8],
            [0.5, 0.3, 0.2],
        ]
    )
    metrics, curves = compute_metrics(
        y_true,
        y_pred,
        probs,
        ["a", "b", "c"],
        split="test",
        threshold=0.6,
        error_cost=5,
        referral_cost=1,
        n_boot=20,
        seed=42,
    )
    assert metrics["accuracy"] == round(4 / 6, 6)
    assert metrics["n_samples"] == 6
    assert metrics["n_classes_configured"] == 3
    assert len(metrics["per_class"]) == 3
    assert all(
        set(row)
        >= {"class_name", "support", "precision", "recall", "f1", "roc_auc", "average_precision"}
        for row in metrics["per_class"]
    )
    assert metrics["confusion_matrix"]["labels"] == ["a", "b", "c"]
    assert metrics["bootstrap_ci95"]["bootstrap"] == 20
    assert metrics["calibration"]["ece"] >= 0
    assert metrics["rejection"]["threshold"] == 0.6
    assert metrics["rejection"]["coverage"] == round(4 / 6, 6)
    assert metrics["rejection"]["selective_accuracy"] == 1.0
    assert metrics["rejection"]["referrals"] == 2
    assert metrics["rejection"]["cost"] == 2.0
    assert set(curves) == {"roc", "pr", "calibration", "coverage_accuracy"}
    assert "a" in curves["roc"] and "a" in curves["pr"]
    assert curves["coverage_accuracy"]["thresholds"][-1] == 0.98


def test_calibration_and_rejection_are_bounded_and_cost_aware():
    logits = np.array(
        [
            [4.0, -1.0, -1.0],
            [-1.0, 3.0, -1.0],
            [-1.0, -1.0, 2.0],
            [2.0, 0.0, 0.0],
            [0.0, 2.0, 0.0],
            [0.0, 0.0, 2.0],
        ]
    )
    labels = np.array([0, 1, 2, 0, 1, 2])
    calib = fit_calibration(logits, labels, error_cost=5, referral_cost=1)
    assert 0.05 <= calib["temperature"] <= 20
    assert 0.0 <= calib["reject_threshold"] <= 1.0
    assert calib["fitted_on"] == "val"
    assert calib["n_val"] == 6
    assert 0.0 <= calib["ece_before"] <= 1.0
    assert 0.0 <= calib["ece_after"] <= 1.0
    assert 0.0 <= calib["brier_before"] <= 1.0

    curve = coverage_accuracy_curve(
        np.array([[0.9, 0.1], [0.2, 0.8], [0.6, 0.4]]), np.array([0, 1, 0])
    )
    assert len(curve["thresholds"]) == len(curve["coverage"]) == len(curve["selective_accuracy"])
    assert curve["coverage"] == sorted(curve["coverage"], reverse=True)
    assert all(v is None or 0.0 <= v <= 1.0 for v in curve["selective_accuracy"])

    misclassified = np.array([[0.45, 0.55]])
    reject = select_reject_threshold(misclassified, np.array([0]), error_cost=5, referral_cost=1)
    assert reject["threshold"] > 0.55
    assert reject["referrals"] == 1
    assert reject["accepted_errors"] == 0
    assert reject["cost"] <= 5.0
    assert 0.0 <= ece(misclassified, np.array([0])) <= 1.0
