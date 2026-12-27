"""Group rows that are copies of each other, then split without separating a group.

DIFrauD has no sender, speaker or thread column, so a group is "the same message up to
digits, links, punctuation and small edits". Raw rows that carry a ``group_id`` are also
grouped by it.
"""

import hashlib
import re
from collections import defaultdict

import numpy as np

from ..config import SPLITS, DataConfig
from ..errors import DataError
from .ingest import Example

_SHINGLE = 3
_BANDS, _ROWS = 16, 4  # catches pairs down to a Jaccard similarity of about 0.5
_MAX_WORDS = 400
_NON_WORD = re.compile(r"[^\w#]+|_")


def template_key(clean: str) -> str:
    """Identity of a message once digits, case, placeholders and punctuation are ignored."""
    text = re.sub(r"<(?:URL|EMAIL|USER)>", " ", clean).lower()
    return _NON_WORD.sub(" ", re.sub(r"\d+", "#", text)).strip()


class _UnionFind:
    def __init__(self, size: int):
        self.parent = list(range(size))

    def find(self, i: int) -> int:
        while self.parent[i] != i:
            self.parent[i] = self.parent[self.parent[i]]
            i = self.parent[i]
        return i

    def union(self, a: int, b: int) -> None:
        a, b = self.find(a), self.find(b)
        self.parent[max(a, b)] = min(a, b)


def _minhash(keys: list[str]) -> tuple[np.ndarray, np.ndarray]:
    """Signatures for keys long enough to compare, and the index of each in ``keys``."""
    rng = np.random.default_rng(0)
    bits = rng.integers(0, 2**63, size=(2, _BANDS * _ROWS), dtype=np.uint64)
    multipliers, offsets = bits[0] | np.uint64(1), bits[1]
    positions = rng.integers(0, 2**63, size=_SHINGLE, dtype=np.uint64) | np.uint64(1)

    vocabulary: dict[str, int] = {}
    signatures, index = [], []
    for i, key in enumerate(keys):
        words = key.split()[:_MAX_WORDS]
        if len(words) < _SHINGLE + 2:
            continue
        for word in words:
            if word not in vocabulary:
                digest = hashlib.blake2b(word.encode(), digest_size=8).digest()
                vocabulary[word] = int.from_bytes(digest, "little")
        hashed = np.array([vocabulary[w] for w in words], dtype=np.uint64)
        windows = np.lib.stride_tricks.sliding_window_view(hashed, _SHINGLE)
        shingles = (windows * positions).sum(axis=1, dtype=np.uint64)
        mixed = shingles[:, None] * multipliers + offsets
        # The low bits of a multiply are weak; fold the high bits in before taking the minimum.
        signatures.append((mixed ^ (mixed >> np.uint64(31))).min(axis=0))
        index.append(i)
    shape = (len(signatures), _BANDS * _ROWS)
    return np.array(signatures, dtype=np.uint64).reshape(shape), np.array(index, dtype=np.int64)


def assign_groups(examples: list[Example], clean: list[str], threshold: float) -> list[int]:
    """A group id per row. Ids are the lowest row index in the group."""
    groups = _UnionFind(len(examples))

    first_row: dict[str, int] = {}
    entity_row: dict[tuple[str, str], int] = {}
    for i, (example, text) in enumerate(zip(examples, clean, strict=True)):
        # Messages with no letters or digits left fall back to their exact text.
        groups.union(i, first_row.setdefault(template_key(text) or text, i))
        if example.entity is not None:
            groups.union(i, entity_row.setdefault((example.domain, example.entity), i))

    keys = list(first_row)
    signatures, index = _minhash(keys)
    rows = np.array(list(first_row.values()), dtype=np.int64)[index]
    for band in range(_BANDS):
        block = signatures[:, band * _ROWS : (band + 1) * _ROWS]
        buckets: dict[bytes, list[int]] = defaultdict(list)
        for i, signature in enumerate(block):
            buckets[signature.tobytes()].append(i)
        for members in buckets.values():
            if len(members) < 2:
                continue
            # Compare to one anchor per bucket: linear, and other bands offer other anchors.
            anchor, rest = members[0], np.array(members[1:])
            similar = (signatures[rest] == signatures[anchor]).mean(axis=1) >= threshold
            for i in rest[similar]:
                groups.union(int(rows[anchor]), int(rows[i]))
    return [groups.find(i) for i in range(len(examples))]


def _group_split(examples: list[Example], groups: list[int], cfg: DataConfig, seed: int):
    """Give each (domain, label) stratum the requested proportions, one whole group at a time."""
    members: dict[int, list[int]] = defaultdict(list)
    for i, group in enumerate(groups):
        members[group].append(i)
    strata: dict[tuple[str, int], list[int]] = defaultdict(list)
    for group, rows in members.items():
        strata[(examples[rows[0]].domain, examples[rows[0]].label)].append(group)

    fractions = {"validation": cfg.validation_fraction, "test": cfg.test_fraction}
    assignment = [""] * len(examples)
    rng = np.random.default_rng(seed)
    for stratum in sorted(strata):
        ids = np.array(sorted(strata[stratum]))
        rng.shuffle(ids)
        total = sum(len(members[g]) for g in ids)
        room = {name: round(total * fraction) for name, fraction in fractions.items()}
        for group in ids:
            size = len(members[group])
            split = next((name for name in room if size <= room[name]), "train")
            if split != "train":
                room[split] -= size
            for i in members[group]:
                assignment[i] = split
    return assignment


def _official_split(examples: list[Example], groups: list[int]):
    """Publisher splits, minus rows whose group also appears in a later split."""
    present = {
        s: {g for e, g in zip(examples, groups, strict=True) if e.source_split == s} for s in SPLITS
    }
    blocked = {
        "train": present["validation"] | present["test"],
        "validation": present["test"],
        "test": set(),
    }
    return [
        None if g in blocked[e.source_split] else e.source_split
        for e, g in zip(examples, groups, strict=True)
    ]


def assign_splits(
    examples: list[Example], groups: list[int], cfg: DataConfig, seed: int
) -> list[str | None]:
    """A split per row; ``None`` means drop the row."""
    if cfg.split_strategy == "published":
        return [e.source_split for e in examples]
    if cfg.split_strategy == "official":
        return _official_split(examples, groups)
    return _group_split(examples, groups, cfg, seed)


def assert_no_leakage(groups_by_split: dict[str, set[int]]) -> None:
    for i, first in enumerate(SPLITS):
        for second in SPLITS[i + 1 :]:
            shared = groups_by_split[first] & groups_by_split[second]
            if shared:
                raise DataError(f"{len(shared)} groups appear in both {first} and {second}")
