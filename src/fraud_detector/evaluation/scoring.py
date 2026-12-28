"""Batched forward passes over a dataset, and the held-out test report."""

from dataclasses import dataclass

import numpy as np
import torch

from ..config import DOMAINS, SHARED
from ..data.dataset import EncodedDataset, eval_batches, pad
from ..errors import is_out_of_memory
from ..logs import heartbeat
from ..model import MultiDomainFraudModel
from ..training.interrupt import stop_point
from .calibration import Calibration, margin
from .metrics import multi_domain_report


@torch.inference_mode()
def collect_logits(
    model: MultiDomainFraudModel,
    variant: str,
    dataset: EncodedDataset,
    indices: np.ndarray,
    max_tokens: int,
    pad_id: int,
    dtype: torch.dtype | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Fraud and domain logits, in the order of ``indices``.

    ``dtype`` enables autocast: faster on a GPU, for scoring checkpoints during training.
    Calibration and test reports keep full precision, which is what serving uses.
    """
    device = next(model.parameters()).device
    model.activate(variant)
    model.eval()
    fraud = np.empty((len(dataset), 2), dtype=np.float32)
    domain = np.empty((len(dataset), len(DOMAINS)), dtype=np.float32)
    batches = eval_batches(dataset.lengths, indices, max_tokens)[::-1]
    while batches:
        stop_point()
        rows = batches.pop()
        inputs = pad([dataset.input_ids[i] for i in rows], pad_id)
        output = None
        try:
            with torch.autocast(device.type, dtype=dtype, enabled=dtype is not None):
                output = model(**{k: v.to(device) for k, v in inputs.items()})
        except (RuntimeError, MemoryError) as exc:
            if not is_out_of_memory(exc) or len(rows) == 1:
                raise
        if output is None:  # did not fit in memory
            if device.type == "cuda":
                torch.cuda.empty_cache()
            batches += [rows[len(rows) // 2 :], rows[: len(rows) // 2]]
            continue
        heartbeat()
        fraud[rows] = output.fraud_logits.float().cpu().numpy()
        domain[rows] = output.domain_logits.float().cpu().numpy()
    return fraud[indices], domain[indices]


@dataclass(frozen=True)
class HeldOutScores:
    """Raw scores for every test row, for the shared model and the row's own domain adapter."""

    margins: dict[str, np.ndarray]  # "shared" | "domain"
    routed: np.ndarray  # did the domain classifier find the true domain?
    domain_ids: np.ndarray  # the true domain


def score_test(
    model: MultiDomainFraudModel, dataset: EncodedDataset, max_tokens: int, pad_id: int
) -> HeldOutScores:
    everything = np.arange(len(dataset))
    shared_logits, domain_logits = collect_logits(
        model, SHARED, dataset, everything, max_tokens, pad_id
    )
    adapter_logits = np.empty_like(shared_logits)
    for domain in DOMAINS:
        rows = dataset.domain_indices(domain)
        adapter_logits[rows], _ = collect_logits(model, domain, dataset, rows, max_tokens, pad_id)
    margins = {"shared": margin(shared_logits), "domain": margin(adapter_logits)}
    routed = domain_logits.argmax(axis=1) == dataset.domain_ids
    return HeldOutScores(margins, routed, dataset.domain_ids)


def test_report(
    scores: HeldOutScores, labels: np.ndarray, calibrations: dict[str, dict[str, Calibration]]
) -> dict:
    """Compare the shared model with the domain adapters, raw and calibrated.

    Every row is scored with its true domain; ``routing`` reports separately how often the
    domain classifier would have found that domain itself.
    """
    report, domain_ids = {}, scores.domain_ids
    raw = {d: Calibration() for d in DOMAINS}
    for kind, margins in scores.margins.items():
        report[kind] = {
            name: multi_domain_report(labels, *decide(margins, domain_ids, fitted), domain_ids)
            for name, fitted in (("calibrated", calibrations[kind]), ("uncalibrated", raw))
        }
    report["routing"] = {
        "accuracy": float(scores.routed.mean()),
        "per_domain_recall": {
            d: float(scores.routed[domain_ids == i].mean()) for i, d in enumerate(DOMAINS)
        },
    }
    return report


def decide(
    margins: np.ndarray, domain_ids: np.ndarray, calibration: dict[str, Calibration]
) -> tuple[np.ndarray, np.ndarray]:
    """Calibrated fraud probabilities and 0/1 decisions."""
    probs = np.empty(len(margins))
    predictions = np.empty(len(margins), dtype=np.int64)
    for i, domain in enumerate(DOMAINS):
        rows = domain_ids == i
        probs[rows] = calibration[domain].probabilities(margins[rows])
        predictions[rows] = probs[rows] >= calibration[domain].threshold
    return probs, predictions
