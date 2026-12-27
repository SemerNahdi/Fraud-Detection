"""Paired bootstrap over test messages and training seeds.

A draw resamples whole groups of near-copies within each domain, because copies are not
independent evidence. Every system and row subset is scored on the same draws, so differences are
paired. Position 0 of every result is the observed data; the rest are resamples.
"""

from dataclasses import dataclass

import numpy as np

from ..config import DOMAINS

METRICS = ("fraud_f1", "fraud_f1_argmax", "class_macro_f1", "average_precision")


@dataclass(frozen=True)
class SystemOutput:
    """One system's output for every test row."""

    probs: np.ndarray  # calibrated fraud probability
    flagged: np.ndarray  # decision at the threshold tuned on validation data
    flagged_argmax: np.ndarray  # decision of the raw classifier, as most papers report


def draw_weights(domain_ids: np.ndarray, groups: np.ndarray, draws: int, seed: int) -> np.ndarray:
    """[1 + draws, rows]: how often each row counts. Position 0 counts every row once."""
    rng = np.random.default_rng(seed)
    weights = np.ones((1 + draws, len(groups)), dtype=np.float32)
    for domain in np.unique(domain_ids):
        rows = np.flatnonzero(domain_ids == domain)
        _, member = np.unique(groups[rows], return_inverse=True)
        size = member.max() + 1
        counts = rng.multinomial(size, np.full(size, 1 / size), size=draws)
        weights[1:, rows] = counts[:, member]
    return weights


def _f1(weights: np.ndarray, truth: np.ndarray, called: np.ndarray) -> np.ndarray:
    hits = weights @ (truth & called)
    return 2 * hits / np.maximum(weights @ truth.astype(int) + weights @ called.astype(int), 1)


def _average_precision(weights: np.ndarray, truth: np.ndarray, probs: np.ndarray) -> np.ndarray:
    order = np.argsort(-probs, kind="stable")
    ranked = probs[order]
    # Rows with equal scores enter together.
    cuts = np.flatnonzero(np.append(ranked[1:] < ranked[:-1], True))
    weights = weights[:, order].astype(np.float64)
    flagged = np.cumsum(weights, axis=1)[:, cuts]
    hits = np.cumsum(weights * truth[order], axis=1)[:, cuts]
    gained = np.diff(hits, axis=1, prepend=0)
    total = hits[:, -1]
    area = (gained * hits / np.maximum(flagged, 1)).sum(axis=1)
    return np.where(total > 0, area / np.maximum(total, 1), np.nan)


def score(
    weights: np.ndarray, labels: np.ndarray, domain_ids: np.ndarray, output: SystemOutput
) -> dict[str, np.ndarray]:
    """Each metric as [1 + draws, domains]. A domain without fraud rows has no defined score."""
    result = {m: np.full((len(weights), len(DOMAINS)), np.nan) for m in METRICS}
    for i in range(len(DOMAINS)):
        rows = np.flatnonzero(domain_ids == i)
        w, fraud = weights[:, rows], labels[rows] == 1
        if not (w[0] @ fraud):
            continue
        flagged, argmax = output.flagged[rows].astype(bool), output.flagged_argmax[rows] == 1
        fraud_f1 = _f1(w, fraud, flagged)
        result["fraud_f1"][:, i] = fraud_f1
        result["fraud_f1_argmax"][:, i] = _f1(w, fraud, argmax)
        result["class_macro_f1"][:, i] = (fraud_f1 + _f1(w, ~fraud, ~flagged)) / 2
        result["average_precision"][:, i] = _average_precision(w, fraud, output.probs[rows])
    return result


def seed_average(values: np.ndarray, seed: int) -> np.ndarray:
    """[seeds, 1 + draws] -> [1 + draws], also resampling which training seeds were run.

    The same ``seed`` picks the same training seeds for two systems, keeping them paired.
    """
    count, width = values.shape
    picks = np.random.default_rng(seed).integers(0, count, size=(count, width))
    picks[:, 0] = np.arange(count)
    return np.take_along_axis(values, picks, axis=0).mean(axis=0)


def interval(values: np.ndarray) -> dict[str, float]:
    """The observed value and the central 95% of the resamples."""
    low, high = np.nanpercentile(values[1:], [2.5, 97.5])
    return {"value": float(values[0]), "low": float(low), "high": float(high)}
