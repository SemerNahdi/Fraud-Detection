"""Batched forward passes over a dataset, and the held-out test report."""

import numpy as np
import torch

from ..config import DOMAINS, SHARED
from ..data.dataset import EncodedDataset, eval_batches, pad
from ..model import MultiDomainFraudModel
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
    for rows in eval_batches(dataset.lengths, indices, max_tokens):
        inputs = pad([dataset.input_ids[i] for i in rows], pad_id)
        with torch.autocast(device.type, dtype=dtype, enabled=dtype is not None):
            output = model(**{k: v.to(device) for k, v in inputs.items()})
        fraud[rows] = output.fraud_logits.float().cpu().numpy()
        domain[rows] = output.domain_logits.float().cpu().numpy()
    return fraud[indices], domain[indices]


def test_report(
    model: MultiDomainFraudModel,
    dataset: EncodedDataset,
    calibrations: dict[str, dict[str, Calibration]],
    max_tokens: int,
    pad_id: int,
) -> dict:
    """Compare the shared model with the domain adapters, raw and calibrated.

    Every row is scored with its true domain; ``routing`` reports separately how often the
    domain classifier would have found that domain itself.
    """
    everything = np.arange(len(dataset))
    shared_logits, domain_logits = collect_logits(
        model, SHARED, dataset, everything, max_tokens, pad_id
    )
    adapter_logits = np.empty_like(shared_logits)
    for domain in DOMAINS:
        rows = dataset.domain_indices(domain)
        adapter_logits[rows], _ = collect_logits(model, domain, dataset, rows, max_tokens, pad_id)

    report = {}
    for kind, logits in (("shared", shared_logits), ("domain", adapter_logits)):
        margins = margin(logits)
        report[kind] = {
            "calibrated": _score(dataset, margins, calibrations[kind]),
            "uncalibrated": _score(dataset, margins, {d: Calibration() for d in DOMAINS}),
        }
    hits = domain_logits.argmax(axis=1) == dataset.domain_ids
    report["routing"] = {
        "accuracy": float(hits.mean()),
        "per_domain_recall": {d: float(hits[dataset.domain_indices(d)].mean()) for d in DOMAINS},
    }
    return report


def _score(dataset: EncodedDataset, margins: np.ndarray, calibration: dict[str, Calibration]):
    probs = np.empty(len(dataset))
    predictions = np.empty(len(dataset), dtype=np.int64)
    for domain in DOMAINS:
        rows = dataset.domain_indices(domain)
        probs[rows] = calibration[domain].probabilities(margins[rows])
        predictions[rows] = probs[rows] >= calibration[domain].threshold
    return multi_domain_report(dataset.labels, probs, predictions, dataset.domain_ids)
