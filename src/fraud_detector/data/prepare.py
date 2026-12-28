"""Raw JSONL -> cleaned, deduplicated, leak-free splits with a manifest."""

import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from ..config import DOMAIN_TO_ID, DOMAINS, SPLITS, Config
from ..errors import DataError
from ..files import read_json, write_durable, write_json
from ..logs import EventLogger
from .ingest import Example, load_raw, raw_files
from .preprocess import clean_text
from .split import assert_no_leakage, assign_groups, assign_splits

log = EventLogger("data.prepare")
_MANIFEST = "manifest.json"


def _deduplicate(examples: list[Example], clean: list[str], groups: list[int]):
    """Drop empty rows, repeated model inputs, and inputs that carry both labels."""
    labels = defaultdict(set)
    for example, text in zip(examples, clean, strict=True):
        labels[(example.domain, text)].add(example.label)
    dropped, seen, kept = Counter(), {}, []
    # Test copies are kept over train copies so an official test split stays intact.
    order = sorted(range(len(examples)), key=lambda i: -SPLITS.index(examples[i].source_split))
    for i in order:
        key = (examples[i].domain, clean[i])
        if not clean[i]:
            dropped["empty"] += 1
        elif len(labels[key]) > 1:
            dropped["conflicting_labels"] += 1
        elif key in seen:
            dropped["duplicate"] += 1
        else:
            seen[key] = i
            kept.append(i)
    kept.sort()
    return [examples[i] for i in kept], [clean[i] for i in kept], [groups[i] for i in kept], dropped


def prepare(cfg: Config) -> dict:
    """Write ``{train,validation,test}.jsonl`` and return the manifest."""
    identity = _identity(cfg)
    examples = load_raw(cfg.paths.raw_dir)
    clean = [clean_text(e.text) for e in examples]
    groups = assign_groups(examples, clean, cfg.data.near_duplicate_threshold)
    published = cfg.data.split_strategy == "published"
    dropped: Counter = Counter()
    if not published:  # that split keeps every released row, to match published results
        examples, clean, groups, dropped = _deduplicate(examples, clean, groups)
    splits = assign_splits(examples, groups, cfg.data, cfg.train.seed)
    dropped["leaks_into_later_split"] = splits.count(None)

    rows = {name: [] for name in SPLITS}
    for example, text, group, split in zip(examples, clean, groups, splits, strict=True):
        if split is not None:
            rows[split].append(
                {"domain": example.domain, "label": example.label, "group": group, "text": text}
            )
    if not published:
        _check_leakage(rows)
    _check_labels(rows)

    out = cfg.paths.processed_dir
    hashes = {}
    for name in SPLITS:
        payload = "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows[name]).encode()
        write_durable(out / f"{name}.jsonl", payload)
        hashes[name] = hashlib.sha256(payload).hexdigest()
    counts = {name: {d: _count(rows[name], d) for d in DOMAINS} for name in SPLITS}
    manifest = {
        **identity,
        "dropped": dict(dropped),
        "counts": counts,
        "sha256": hashes,
    }
    # Last, so an interrupted `prepare` leaves files that fail the hash check.
    write_json(out / _MANIFEST, manifest)
    log.info("prepared", rows={n: len(r) for n, r in rows.items()}, dropped=dict(dropped))
    return manifest


def _identity(cfg: Config) -> dict:
    """The part of the manifest that says what the prepared data was made from."""
    digest = hashlib.sha256()
    for path, _, _ in raw_files(cfg.paths.raw_dir):
        if path.is_file():  # load_raw reports missing files
            digest.update(hashlib.sha256(path.read_bytes()).digest())
    return {
        "data": cfg.data.model_dump(mode="json"),
        "seed": cfg.train.seed,
        "raw_sha256": digest.hexdigest(),
    }


def prepare_if_needed(cfg: Config) -> None:
    """Keep intact prepared data made from the same raw files with the same settings.

    Besides saving time, this keeps the rows fixed for the whole of a long experiment, even if a
    library is upgraded in between.
    """
    manifest = read_json(cfg.paths.processed_dir / _MANIFEST) or {}
    if all(manifest.get(key) == value for key, value in _identity(cfg).items()):
        try:
            load_prepared(cfg.paths.processed_dir)
            return
        except DataError as exc:
            log.warning("prepared_data_damaged", error=str(exc))
    prepare(cfg)


def _count(rows: list[dict], domain: str) -> dict[str, int]:
    labels = Counter(r["label"] for r in rows if r["domain"] == domain)
    return {"legitimate": labels[0], "fraud": labels[1]}


def _check_labels(rows: dict[str, list[dict]]) -> None:
    for name in SPLITS:
        for domain in DOMAINS:
            counts = _count(rows[name], domain)
            if not all(counts.values()):
                raise DataError(f"{domain}/{name} needs both labels, got {counts}")


def _check_leakage(rows: dict[str, list[dict]]) -> None:
    assert_no_leakage({name: {r["group"] for r in rows[name]} for name in SPLITS})


def labels_and_domains(rows: list[dict]) -> tuple[np.ndarray, np.ndarray]:
    """The label and the domain id of every row."""
    labels = np.array([r["label"] for r in rows], dtype=np.int64)
    return labels, np.array([DOMAIN_TO_ID[r["domain"]] for r in rows], dtype=np.int64)


def seen_in_training(rows: dict[str, list[dict]]) -> np.ndarray:
    """Which test rows have a near-copy in train or validation. Only ``published`` has any."""
    known = {r["group"] for name in ("train", "validation") for r in rows[name]}
    return np.array([r["group"] in known for r in rows["test"]], dtype=bool)


def load_prepared(processed_dir: Path) -> tuple[dict[str, list[dict]], str]:
    """Verified rows per split, and a fingerprint of exactly this data."""
    try:
        manifest = json.loads((processed_dir / _MANIFEST).read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise DataError(f"No prepared data in {processed_dir}; run `prepare` first") from exc
    rows = {}
    for name in SPLITS:
        path = processed_dir / f"{name}.jsonl"
        try:
            payload = path.read_bytes()
        except OSError as exc:
            raise DataError(f"Missing {path}; run `prepare` again") from exc
        if hashlib.sha256(payload).hexdigest() != manifest["sha256"][name]:
            raise DataError(f"{path} does not match its manifest; run `prepare` again")
        rows[name] = [json.loads(line) for line in payload.decode().split("\n") if line]
    if manifest["data"]["split_strategy"] == "published":
        log.warning("test_split_contains_training_copies", rows=int(seen_in_training(rows).sum()))
    else:
        _check_leakage(rows)
    digest = hashlib.sha256("".join(manifest["sha256"][n] for n in SPLITS).encode())
    return rows, digest.hexdigest()[:16]
