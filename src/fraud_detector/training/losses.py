"""Training objective."""

import torch
import torch.nn.functional as F


def fraud_loss(
    logits: torch.Tensor, labels: torch.Tensor, weights: torch.Tensor, focal_gamma: float = 0.0
) -> torch.Tensor:
    """Class-weighted cross-entropy, or focal loss when ``focal_gamma`` > 0.

    Divides by the batch size, not by the sum of weights as ``cross_entropy(weight=...)``
    does. With small batches and rare fraud most batches hold a single class, and dividing by
    the weights would cancel them.
    """
    losses = F.cross_entropy(logits.float(), labels, reduction="none")
    if focal_gamma > 0:
        losses = (1 - torch.exp(-losses)) ** focal_gamma * losses
    return (weights * losses).mean()


def multitask_loss(output, batch: dict, focal_gamma: float, domain_weight: float) -> torch.Tensor:
    fraud = fraud_loss(output.fraud_logits, batch["labels"], batch["weights"], focal_gamma)
    if domain_weight == 0:
        return fraud
    domain = F.cross_entropy(output.domain_logits.float(), batch["domain_ids"])
    return (1 - domain_weight) * fraud + domain_weight * domain
