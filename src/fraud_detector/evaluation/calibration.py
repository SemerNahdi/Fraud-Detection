"""Turn raw logits into usable probabilities and decisions.

Class weighting shifts the model's scores away from true fraud rates, by a different amount
in each domain. Platt scaling corrects slope and offset; temperature scaling alone cannot
fix an offset. Fitted on validation data only.
"""

from dataclasses import asdict, dataclass

import numpy as np

from ..logs import EventLogger

log = EventLogger("evaluation.calibration")
_MIN_PER_CLASS = 10


@dataclass(frozen=True)
class Calibration:
    slope: float = 1.0
    offset: float = 0.0
    threshold: float = 0.5

    def probabilities(self, margins: np.ndarray) -> np.ndarray:
        scores = np.clip(self.slope * margins + self.offset, -60, 60)
        return 1 / (1 + np.exp(-scores))

    def to_dict(self) -> dict:
        return asdict(self)


def margin(fraud_logits: np.ndarray) -> np.ndarray:
    return (fraud_logits[:, 1] - fraud_logits[:, 0]).astype(np.float64)


def tie_cuts(ranked: np.ndarray) -> np.ndarray:
    """Where descending scores can be cut: rows with equal scores stay together."""
    return np.flatnonzero(np.append(ranked[1:] < ranked[:-1], True))


def best_threshold(labels: np.ndarray, probs: np.ndarray) -> float:
    """The cut with the highest mean F1 of both classes, midway between neighbouring scores.

    Fraud F1 alone rewards flagging everything where fraud is common: on political statements
    (64% fraud) that scores 0.78, as much as a real classifier.
    """
    order = np.argsort(-probs, kind="stable")
    ranked, hits = probs[order], np.cumsum(labels[order])
    flagged = np.arange(1, len(ranked) + 1)
    fraud, total = labels.sum(), len(labels)
    fraud_f1 = 2 * hits / (flagged + fraud)
    cleared_right = total - flagged - (fraud - hits)
    honest_f1 = 2 * cleared_right / np.maximum(1, 2 * total - flagged - fraud)
    f1 = fraud_f1 + honest_f1
    cuts = tie_cuts(ranked)
    best = cuts[np.argmax(f1[cuts])]
    return float((ranked[best] + ranked[best + 1]) / 2) if best + 1 < len(ranked) else 0.0


def _logistic_fit(margins: np.ndarray, labels: np.ndarray) -> tuple[float, float]:
    """One-feature logistic regression by damped Newton steps.

    The small ridge keeps the slope finite when the classes are perfectly separated.
    """
    center, scale = margins.mean(), margins.std() or 1.0
    design = np.column_stack([(margins - center) / scale, np.ones(len(margins))])
    ridge = np.array([1e-2, 0.0])

    def objective(w: np.ndarray) -> float:
        z = design @ w
        return float((np.logaddexp(0, z) - labels * z).sum() + (ridge * w * w).sum() / 2)

    weights = np.zeros(2)
    for _ in range(100):
        probs = 1 / (1 + np.exp(-np.clip(design @ weights, -60, 60)))
        gradient = design.T @ (probs - labels) + ridge * weights
        curvature = (design * (probs * (1 - probs))[:, None]).T @ design + np.diag(ridge + 1e-9)
        step = np.linalg.solve(curvature, gradient)
        size = 1.0
        while objective(weights - size * step) > objective(weights) and size > 1e-6:
            size /= 2
        weights = weights - size * step
        if np.abs(size * step).max() < 1e-8:
            break
    slope = weights[0] / scale
    return float(slope), float(weights[1] - slope * center)


def fit_calibration(margins: np.ndarray, labels: np.ndarray, name: str) -> Calibration:
    if min(labels.sum(), len(labels) - labels.sum()) < _MIN_PER_CLASS:
        log.warning("calibration_skipped", name=name, reason="too few rows of one class")
        return Calibration()
    slope, offset = _logistic_fit(margins, labels)
    if slope <= 0:
        log.warning("calibration_skipped", name=name, reason="scores do not rank fraud higher")
        return Calibration()
    fitted = Calibration(slope, offset)
    return Calibration(slope, offset, best_threshold(labels, fitted.probabilities(margins)))
