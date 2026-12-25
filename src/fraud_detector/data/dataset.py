"""Pre-tokenized dataset, length-bucketed resumable batching, and dynamic padding."""

from collections import Counter, defaultdict
from collections.abc import Iterator

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset, Sampler

from ..config import DOMAIN_TO_ID, Config
from .preprocess import encode

_PAD_MULTIPLE = 8
_BUCKET_BATCHES = 50


def class_weights(rows: list[dict], cap: float) -> dict[tuple[str, int], float]:
    """Balanced weights within each domain, capped, then scaled to average 1 per domain.

    Averaging 1 keeps every domain's share of the shared loss equal to its share of the rows.
    """
    counts = Counter((r["domain"], r["label"]) for r in rows)
    totals = Counter(r["domain"] for r in rows)
    raw = {key: min(totals[key[0]] / (2 * n), cap) for key, n in counts.items()}
    mass = defaultdict(float)
    for (domain, label), weight in raw.items():
        mass[domain] += weight * counts[(domain, label)]
    return {key: weight * totals[key[0]] / mass[key[0]] for key, weight in raw.items()}


class EncodedDataset(Dataset):
    def __init__(
        self,
        rows: list[dict],
        tokenizer,
        max_length: dict[str, int],
        weights: dict[tuple[str, int], float] | None = None,
    ):
        limits = [max_length[r["domain"]] for r in rows]
        self.input_ids = encode(tokenizer, [r["text"] for r in rows], limits)
        self.lengths = np.array([len(ids) for ids in self.input_ids], dtype=np.int64)
        self.labels = np.array([r["label"] for r in rows], dtype=np.int64)
        self.domain_ids = np.array([DOMAIN_TO_ID[r["domain"]] for r in rows], dtype=np.int64)
        self.weights = np.array(
            [weights[(r["domain"], r["label"])] if weights else 1.0 for r in rows],
            dtype=np.float32,
        )

    def __len__(self) -> int:
        return len(self.input_ids)

    def __getitem__(self, i: int):
        return self.input_ids[i], self.labels[i], self.domain_ids[i], self.weights[i]

    def domain_indices(self, domain: str) -> np.ndarray:
        return np.flatnonzero(self.domain_ids == DOMAIN_TO_ID[domain])


def _width(longest: int) -> int:
    return -(-longest // _PAD_MULTIPLE) * _PAD_MULTIPLE


class Collator:
    """Split one optimizer batch into padded forward passes that fit the token budget."""

    def __init__(self, pad_id: int, max_tokens: int):
        self.pad_id, self.max_tokens = pad_id, max_tokens

    def __call__(self, batch) -> list[dict[str, torch.Tensor]]:
        # The sampler sorts each batch by length, so neighbours pad well together.
        size = max(1, self.max_tokens // _width(max(len(row[0]) for row in batch)))
        return [self._collate(batch[i : i + size]) for i in range(0, len(batch), size)]

    def _collate(self, batch) -> dict[str, torch.Tensor]:
        ids, labels, domain_ids, weights = zip(*batch, strict=True)
        return {
            **pad(ids, self.pad_id),
            "labels": torch.from_numpy(np.array(labels)),
            "domain_ids": torch.from_numpy(np.array(domain_ids)),
            "weights": torch.from_numpy(np.array(weights)),
        }


def pad(ids, pad_id: int) -> dict[str, torch.Tensor]:
    width = _width(max(len(row) for row in ids))
    input_ids = np.full((len(ids), width), pad_id, dtype=np.int64)
    mask = np.zeros_like(input_ids)
    for i, row in enumerate(ids):
        input_ids[i, : len(row)] = row
        mask[i, : len(row)] = 1
    return {"input_ids": torch.from_numpy(input_ids), "attention_mask": torch.from_numpy(mask)}


class BucketBatchSampler(Sampler[list[int]]):
    """Random batches of similar length. Order depends only on (seed, epoch), so it can resume."""

    def __init__(self, indices: np.ndarray, lengths: np.ndarray, batch_size: int, seed: int):
        self.indices, self.lengths = np.asarray(indices), lengths
        self.batch_size, self.seed = batch_size, seed
        self.epoch = self.start_batch = 0

    def set_position(self, epoch: int, start_batch: int = 0) -> None:
        self.epoch, self.start_batch = epoch, start_batch

    def batches_per_epoch(self) -> int:
        return -(-len(self.indices) // self.batch_size)

    def __len__(self) -> int:
        return self.batches_per_epoch() - self.start_batch

    def __iter__(self) -> Iterator[list[int]]:
        rng = np.random.default_rng((self.seed, self.epoch))
        order = rng.permutation(self.indices)
        bucket = self.batch_size * _BUCKET_BATCHES
        batches = []
        for start in range(0, len(order), bucket):
            chunk = order[start : start + bucket]
            chunk = chunk[np.argsort(self.lengths[chunk], kind="stable")]
            batches += [
                chunk[i : i + self.batch_size].tolist()
                for i in range(0, len(chunk), self.batch_size)
            ]
        for i in rng.permutation(len(batches))[self.start_batch :]:
            yield batches[i]


def train_loader(
    dataset: EncodedDataset,
    indices: np.ndarray,
    pad_id: int,
    cfg: Config,
    device: torch.device,
    num_workers: int,
) -> DataLoader:
    sampler = BucketBatchSampler(indices, dataset.lengths, cfg.train.batch_size, cfg.train.seed)
    return DataLoader(
        dataset,
        batch_sampler=sampler,
        collate_fn=Collator(pad_id, cfg.train.max_batch_tokens),
        num_workers=num_workers,
        persistent_workers=num_workers > 0,
        pin_memory=device.type == "cuda",
        # A private generator keeps the loader from drawing on the RNG that dropout uses.
        generator=torch.Generator().manual_seed(cfg.train.seed),
    )


def eval_batches(lengths: np.ndarray, indices: np.ndarray, max_tokens: int) -> list[np.ndarray]:
    """Longest-first batches within the token budget; callers write results back by index."""
    ordered = np.asarray(indices)[np.argsort(-lengths[indices], kind="stable")]
    batches, start = [], 0
    while start < len(ordered):
        size = max(1, max_tokens // _width(int(lengths[ordered[start]])))
        batches.append(ordered[start : start + size])
        start += size
    return batches
