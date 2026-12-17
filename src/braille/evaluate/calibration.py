"""Confidence calibration and cost-based rejection (X18)."""

import numpy as np
import torch
import torch.nn.functional as F


def softmax_np(logits: np.ndarray, temperature: float = 1.0) -> np.ndarray:
    scaled = logits.astype(np.float64) / max(float(temperature), 1e-8)
    scaled = scaled - scaled.max(axis=1, keepdims=True)
    exp = np.exp(scaled)
    return exp / exp.sum(axis=1, keepdims=True)


def fit_temperature(logits: np.ndarray, labels: np.ndarray) -> float:
    """Fit one temperature on validation logits by minimizing NLL."""
    if len(logits) == 0:
        return 1.0
    logits_t = torch.tensor(logits, dtype=torch.float32)
    labels_t = torch.tensor(labels, dtype=torch.long)
    log_temp = torch.zeros(1, dtype=torch.float32, requires_grad=True)
    optimizer = torch.optim.LBFGS([log_temp], lr=0.1, max_iter=100, line_search_fn="strong_wolfe")

    def closure():
        optimizer.zero_grad()
        temperature = torch.exp(log_temp).clamp(0.05, 20.0)
        loss = F.cross_entropy(logits_t / temperature, labels_t)
        loss.backward()
        return loss

    try:
        optimizer.step(closure)
        temp = float(torch.exp(log_temp).clamp(0.05, 20.0).item())
    except Exception:  # noqa: BLE001
        temp = 1.0
    if not np.isfinite(temp) or not 0.05 <= temp <= 20.0:
        return 1.0
    return round(temp, 6)


def ece(probs: np.ndarray, labels: np.ndarray, n_bins: int = 15) -> float:
    confidence = probs.max(axis=1)
    prediction = probs.argmax(axis=1)
    correct = (prediction == labels).astype(np.float64)
    total = len(labels)
    if total == 0:
        return 0.0
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    result = 0.0
    for i in range(n_bins):
        lo, hi = edges[i], edges[i + 1]
        if i == n_bins - 1:
            mask = (confidence >= lo) & (confidence <= hi)
        else:
            mask = (confidence >= lo) & (confidence < hi)
        count = int(mask.sum())
        if count:
            result += (
                count / total * abs(float(correct[mask].mean()) - float(confidence[mask].mean()))
            )
    return float(result)


def brier(probs: np.ndarray, labels: np.ndarray) -> float:
    if len(labels) == 0:
        return 0.0
    onehot = np.zeros_like(probs)
    onehot[np.arange(len(labels)), labels] = 1.0
    return float(np.mean(np.sum((probs - onehot) ** 2, axis=1)))


def nll(probs: np.ndarray, labels: np.ndarray) -> float:
    if len(labels) == 0:
        return 0.0
    true_prob = probs[np.arange(len(labels)), labels]
    return float(-np.mean(np.log(np.clip(true_prob, 1e-12, 1.0))))


def reliability_points(probs: np.ndarray, labels: np.ndarray, n_bins: int = 15) -> list[dict]:
    confidence = probs.max(axis=1)
    prediction = probs.argmax(axis=1)
    correct = (prediction == labels).astype(np.float64)
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    points = []
    for i in range(n_bins):
        lo, hi = edges[i], edges[i + 1]
        if i == n_bins - 1:
            mask = (confidence >= lo) & (confidence <= hi)
        else:
            mask = (confidence >= lo) & (confidence < hi)
        count = int(mask.sum())
        points.append(
            {
                "bin_low": round(float(lo), 4),
                "bin_high": round(float(hi), 4),
                "count": count,
                "confidence": round(float(confidence[mask].mean()), 6) if count else None,
                "accuracy": round(float(correct[mask].mean()), 6) if count else None,
            }
        )
    return points


def select_reject_threshold(
    probs: np.ndarray,
    labels: np.ndarray,
    *,
    error_cost: float = 5.0,
    referral_cost: float = 1.0,
) -> dict:
    """Pick the threshold minimizing error_cost*accepted_errors + referral_cost*referrals.

    Threshold is selected on validation data only.
    """
    confidence = probs.max(axis=1)
    prediction = probs.argmax(axis=1)
    correct = prediction == labels
    n = len(labels)
    if n == 0:
        return {"threshold": None, "coverage": 0.0, "selective_accuracy": 0.0, "cost": 0.0}
    best_cost = referral_cost * n  # reject everything
    best_threshold = 1.000001
    best_accept = 0
    best_errors = 0
    order = np.argsort(-confidence, kind="stable")
    conf_sorted = confidence[order]
    correct_sorted = correct[order]
    accepted = 0
    errors = 0
    i = 0
    while i < n:
        j = i
        while j < n and conf_sorted[j] == conf_sorted[i]:
            j += 1
        accepted = j
        errors = int((~correct_sorted[:accepted]).sum())
        threshold = float(conf_sorted[i])
        cost = error_cost * errors + referral_cost * (n - accepted)
        if cost < best_cost - 1e-12 or (
            abs(cost - best_cost) <= 1e-12 and threshold < best_threshold
        ):
            best_cost = cost
            best_threshold = threshold
            best_accept = accepted
            best_errors = errors
        i = j
    # accepting everything is also represented by threshold 0
    all_cost = error_cost * int((~correct).sum())
    if all_cost <= best_cost + 1e-12:
        best_cost = min(all_cost, best_cost)
        best_threshold = 0.0
        best_accept = n
        best_errors = int((~correct).sum())
    coverage = best_accept / n
    selective_accuracy = 1.0 - best_errors / best_accept if best_accept else 0.0
    return {
        "threshold": round(float(best_threshold), 6),
        "coverage": round(float(coverage), 6),
        "selective_accuracy": round(float(selective_accuracy), 6),
        "accepted": int(best_accept),
        "accepted_errors": int(best_errors),
        "referrals": int(n - best_accept),
        "cost": round(float(best_cost), 6),
    }


def fit_calibration(
    logits: np.ndarray,
    labels: np.ndarray,
    *,
    error_cost: float = 5.0,
    referral_cost: float = 1.0,
) -> dict:
    """Fit temperature and rejection threshold on validation data only."""
    labels = np.asarray(labels, dtype=int)
    probs_before = softmax_np(logits, 1.0)
    temperature = fit_temperature(logits, labels)
    probs_after = softmax_np(logits, temperature)
    reject = select_reject_threshold(
        probs_after, labels, error_cost=error_cost, referral_cost=referral_cost
    )
    return {
        "temperature": float(temperature),
        "reject_threshold": reject["threshold"],
        "error_cost": float(error_cost),
        "referral_cost": float(referral_cost),
        "fitted_on": "val",
        "n_val": int(len(labels)),
        "ece_before": round(ece(probs_before, labels), 6),
        "ece_after": round(ece(probs_after, labels), 6),
        "brier_before": round(brier(probs_before, labels), 6),
        "brier_after": round(brier(probs_after, labels), 6),
        "nll_before": round(nll(probs_before, labels), 6),
        "nll_after": round(nll(probs_after, labels), 6),
        "val_coverage": reject["coverage"],
        "val_selective_accuracy": reject["selective_accuracy"],
        "val_cost": reject["cost"],
        "val_referrals": reject["referrals"],
        "val_accepted_errors": reject["accepted_errors"],
    }


def coverage_accuracy_curve(
    probs: np.ndarray, labels: np.ndarray, thresholds: np.ndarray | None = None
) -> dict:
    if thresholds is None:
        thresholds = np.round(np.arange(0.0, 1.0, 0.02), 4)
    confidence = probs.max(axis=1)
    correct = (probs.argmax(axis=1) == labels).astype(np.float64)
    n = len(labels)
    rows = []
    for t in thresholds:
        mask = confidence >= float(t)
        count = int(mask.sum())
        rows.append(
            {
                "threshold": round(float(t), 4),
                "coverage": round(count / n, 6) if n else 0.0,
                "selective_accuracy": round(float(correct[mask].mean()), 6) if count else None,
            }
        )
    return {
        "thresholds": [r["threshold"] for r in rows],
        "coverage": [r["coverage"] for r in rows],
        "selective_accuracy": [r["selective_accuracy"] for r in rows],
    }
