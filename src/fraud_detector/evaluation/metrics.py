"""Fraud metrics per domain, with macro (mean over domains) and micro (pooled) summaries."""

import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score

from ..config import DOMAINS, Label


def fraud_scores(tp: int, fp: int, fn: int) -> dict[str, float]:
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * tp / (2 * tp + fp + fn) if tp + fp + fn else 0.0
    return {"precision": precision, "recall": recall, "f1": f1}


def expected_calibration_error(labels: np.ndarray, probs: np.ndarray, bins: int = 15) -> float:
    """Mean gap between predicted fraud probability and observed fraud rate, weighted by bin."""
    bucket = np.minimum((probs * bins).astype(int), bins - 1)
    error = 0.0
    for b in np.unique(bucket):
        inside = bucket == b
        error += inside.mean() * abs(probs[inside].mean() - labels[inside].mean())
    return float(error)


def average_precision(labels: np.ndarray, probs: np.ndarray) -> float:
    return float(average_precision_score(labels, probs)) if labels.any() else float("nan")


def binary_report(labels: np.ndarray, probs: np.ndarray, predictions: np.ndarray) -> dict:
    fraud, flagged = labels == Label.FRAUD, predictions == Label.FRAUD
    tp, fp = int((fraud & flagged).sum()), int((~fraud & flagged).sum())
    fn, tn = int((fraud & ~flagged).sum()), int((~fraud & ~flagged).sum())
    scores = fraud_scores(tp, fp, fn)
    return {
        "support": {"legitimate": tn + fp, "fraud": tp + fn},
        "confusion": {"tp": tp, "fp": fp, "fn": fn, "tn": tn},
        "fraud": scores,
        "accuracy": (tp + tn) / len(labels),
        # Mean F1 of the two classes; accuracy is the matching micro average.
        "class_macro_f1": (scores["f1"] + fraud_scores(tn, fn, fp)["f1"]) / 2,
        "average_precision": average_precision(fraud, probs),
        "roc_auc": float(roc_auc_score(fraud, probs)) if 0 < fraud.sum() < len(fraud) else None,
        "ece": expected_calibration_error(labels, probs),
        "brier": float(np.mean((probs - labels) ** 2)),
    }


def multi_domain_report(
    labels: np.ndarray, probs: np.ndarray, predictions: np.ndarray, domain_ids: np.ndarray
) -> dict:
    per_domain = {}
    for i, domain in enumerate(DOMAINS):
        rows = domain_ids == i
        if rows.any():
            per_domain[domain] = binary_report(labels[rows], probs[rows], predictions[rows])
    reports = list(per_domain.values())
    macro = {
        name: float(np.mean([r["fraud"][name] for r in reports]))
        for name in ("precision", "recall", "f1")
    }
    for name in ("class_macro_f1", "average_precision", "ece", "brier"):
        macro[name] = float(np.mean([r[name] for r in reports]))
    return {
        "per_domain": per_domain,
        "macro": macro,
        "micro": binary_report(labels, probs, predictions),
    }
