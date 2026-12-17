"""Classification metrics, bootstrap intervals, ROC/PR and calibration curves."""

import numpy as np
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_recall_fscore_support,
    roc_auc_score,
    roc_curve,
)

from braille.evaluate.calibration import (
    brier,
    coverage_accuracy_curve,
    ece,
    nll,
    reliability_points,
)


def _sample_curve(x: np.ndarray, y: np.ndarray, max_points: int = 201) -> tuple[list, list]:
    if len(x) <= max_points:
        idx = np.arange(len(x))
    else:
        idx = np.unique(np.linspace(0, len(x) - 1, max_points).astype(int))
    return [round(float(v), 6) for v in x[idx]], [round(float(v), 6) for v in y[idx]]


def bootstrap_ci(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    present: list[int],
    n_classes: int,
    *,
    n_boot: int = 1000,
    seed: int = 42,
) -> dict:
    if len(y_true) == 0:
        return {"macro_f1": [None, None], "accuracy": [None, None]}
    rng = np.random.default_rng(seed)
    n = len(y_true)
    f_true = y_true.astype(int)
    f_pred = y_pred.astype(int)
    present_arr = np.asarray(present, dtype=int)
    macro = np.empty(n_boot, dtype=np.float64)
    acc = np.empty(n_boot, dtype=np.float64)
    for b in range(n_boot):
        idx = rng.integers(0, n, size=n)
        pairs = f_true[idx] * n_classes + f_pred[idx]
        cm = np.bincount(pairs, minlength=n_classes * n_classes).reshape(n_classes, n_classes)
        tp = np.diag(cm)[present_arr].astype(np.float64)
        row = cm.sum(axis=1)[present_arr]
        col = cm.sum(axis=0)[present_arr]
        fp = col - tp
        fn = row - tp
        denom = 2 * tp + fp + fn
        f1 = np.divide(2 * tp, denom, out=np.zeros_like(tp), where=denom > 0)
        macro[b] = f1.mean() if len(f1) else 0.0
        acc[b] = np.trace(cm) / n
    return {
        "macro_f1": [
            round(float(np.percentile(macro, 2.5)), 6),
            round(float(np.percentile(macro, 97.5)), 6),
        ],
        "accuracy": [
            round(float(np.percentile(acc, 2.5)), 6),
            round(float(np.percentile(acc, 97.5)), 6),
        ],
        "bootstrap": int(n_boot),
    }


def compute_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    probs: np.ndarray,
    classes: list[str],
    *,
    split: str,
    threshold: float | None = None,
    error_cost: float | None = None,
    referral_cost: float | None = None,
    compute_curves: bool = True,
    n_boot: int = 1000,
    seed: int = 42,
) -> tuple[dict, dict]:
    y_true = np.asarray(y_true, dtype=int)
    y_pred = np.asarray(y_pred, dtype=int)
    probs = np.asarray(probs, dtype=np.float64)
    n_classes = len(classes)
    n = len(y_true)
    present = sorted(int(x) for x in np.unique(y_true))
    precision, recall, f1, support = precision_recall_fscore_support(
        y_true, y_pred, labels=present, average=None, zero_division=0
    )
    # Per-class metrics across the whole configured class table.
    per_class = []
    curves: dict = {"roc": {}, "pr": {}, "calibration": {}, "coverage_accuracy": {}}
    for i, name in enumerate(classes):
        mask_true = y_true == i
        sup = int(mask_true.sum())
        if sup > 0:
            pred_mask = y_pred == i
            tp = int((mask_true & pred_mask).sum())
            fp = int((~mask_true & pred_mask).sum())
            fn = int((mask_true & ~pred_mask).sum())
            prec = tp / (tp + fp) if tp + fp else 0.0
            rec = tp / (tp + fn) if tp + fn else 0.0
            f = 2 * tp / (2 * tp + fp + fn) if tp + fp + fn else 0.0
            auc = ap = None
            if sup < n:
                try:
                    auc = round(float(roc_auc_score(mask_true.astype(int), probs[:, i])), 6)
                    ap = round(
                        float(average_precision_score(mask_true.astype(int), probs[:, i])), 6
                    )
                    if compute_curves:
                        fpr, tpr, _ = roc_curve(mask_true.astype(int), probs[:, i])
                        xs, ys = _sample_curve(fpr, tpr)
                        curves["roc"][name] = {"auc": auc, "fpr": xs, "tpr": ys}
                        p, r, _ = precision_recall_curve(mask_true.astype(int), probs[:, i])
                        xs, ys = _sample_curve(r, p)
                        curves["pr"][name] = {"ap": ap, "recall": xs, "precision": ys}
                except ValueError:
                    pass
            per_class.append(
                {
                    "class_name": name,
                    "support": sup,
                    "precision": round(float(prec), 6),
                    "recall": round(float(rec), 6),
                    "f1": round(float(f), 6),
                    "roc_auc": auc,
                    "average_precision": ap,
                }
            )
        else:
            per_class.append(
                {
                    "class_name": name,
                    "support": 0,
                    "precision": None,
                    "recall": None,
                    "f1": None,
                    "roc_auc": None,
                    "average_precision": None,
                }
            )
    cm = confusion_matrix(y_true, y_pred, labels=list(range(n_classes)))
    acc = float((y_true == y_pred).mean()) if n else 0.0
    macro_precision = float(np.mean(precision)) if len(precision) else 0.0
    macro_recall = float(np.mean(recall)) if len(recall) else 0.0
    macro_f1 = (
        float(f1_score(y_true, y_pred, labels=present, average="macro", zero_division=0))
        if n
        else 0.0
    )
    weighted_f1 = (
        float(f1_score(y_true, y_pred, labels=present, average="weighted", zero_division=0))
        if n
        else 0.0
    )
    macro_f1_all = (
        float(
            f1_score(
                y_true, y_pred, labels=list(range(n_classes)), average="macro", zero_division=0
            )
        )
        if n
        else 0.0
    )
    # Top confusions.
    confusions = []
    for ti in range(n_classes):
        for pi in range(n_classes):
            if ti != pi and cm[ti, pi] > 0:
                confusions.append(
                    {
                        "true_class": classes[ti],
                        "predicted_class": classes[pi],
                        "count": int(cm[ti, pi]),
                    }
                )
    confusions.sort(key=lambda d: (-d["count"], d["true_class"], d["predicted_class"]))
    correctness = y_pred == y_true
    stable = None
    coverage_curve = None
    if compute_curves and n:
        stable = reliability_points(probs, y_true)
        coverage_curve = coverage_accuracy_curve(probs, y_true)
        curves["calibration"] = stable
        curves["coverage_accuracy"] = coverage_curve
    metrics = {
        "split": split,
        "n_samples": int(n),
        "n_classes_configured": n_classes,
        "n_classes_present": len(present),
        "accuracy": round(acc, 6),
        "macro_precision": round(macro_precision, 6),
        "macro_recall": round(macro_recall, 6),
        "macro_f1": round(macro_f1, 6),
        "weighted_f1": round(weighted_f1, 6),
        "macro_f1_all_classes": round(macro_f1_all, 6),
        "bootstrap_ci95": bootstrap_ci(y_true, y_pred, present, n_classes, n_boot=n_boot, seed=seed)
        if compute_curves
        else None,
        "per_class": per_class,
        "confusion_matrix": {"labels": classes, "matrix": cm.tolist()},
        "top_confusions": confusions[:15],
        "calibration": {
            "ece": round(ece(probs, y_true), 6),
            "brier": round(brier(probs, y_true), 6),
            "nll": round(nll(probs, y_true), 6),
            "reliability": stable,
        },
        "rejection": _rejection_metrics(
            probs.max(axis=1), correctness, threshold, error_cost, referral_cost
        ),
    }
    return metrics, curves


def _rejection_metrics(
    confidence: np.ndarray,
    correctness: np.ndarray,
    threshold: float | None,
    error_cost: float | None,
    referral_cost: float | None,
) -> dict:
    n = len(confidence)
    if threshold is None:
        accepted = np.ones(n, dtype=bool)
        threshold_value = None
    else:
        accepted = confidence >= threshold
        threshold_value = round(float(threshold), 6)
    accepted_n = int(accepted.sum())
    errors = int((~correctness[accepted]).sum())
    referrals = n - accepted_n
    result = {
        "threshold": threshold_value,
        "coverage": round(accepted_n / n, 6) if n else 0.0,
        "selective_accuracy": round(float(correctness[accepted].mean()), 6) if accepted_n else None,
        "referrals": int(referrals),
        "accepted_errors": errors,
    }
    if error_cost is not None and referral_cost is not None:
        result["cost"] = round(float(error_cost * errors + referral_cost * referrals), 4)
        result["error_cost"] = float(error_cost)
        result["referral_cost"] = float(referral_cost)
    return result
