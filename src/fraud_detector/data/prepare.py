"""Raw JSONL -> cleaned, deduplicated, leak-free splits with a manifest."""

import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path

from ..config import DOMAINS, SPLITS, Config
from ..errors import DataError
from ..logs import EventLogger
from .ingest import Example, load_raw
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
    examples = load_raw(cfg.paths.raw_dir)
    clean = [clean_text(e.text) for e in examples]
    groups = assign_groups(examples, clean, cfg.data.near_duplicate_threshold)
    examples, clean, groups, dropped = _deduplicate(examples, clean, groups)
    splits = assign_splits(examples, groups, cfg.data, cfg.train.seed)
    dropped["leaks_into_later_split"] = splits.count(None)

    rows = {name: [] for name in SPLITS}
    for example, text, group, split in zip(examples, clean, groups, splits, strict=True):
        if split is not None:
            rows[split].append(
                {"domain": example.domain, "label": example.label, "group": group, "text": text}
            )
    assert_no_leakage({name: {r["group"] for r in rows[name]} for name in SPLITS})
    _check_labels(rows)

    out = cfg.paths.processed_dir
    out.mkdir(parents=True, exist_ok=True)
    hashes = {}
    for name in SPLITS:
        payload = "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows[name]).encode()
        (out / f"{name}.jsonl").write_bytes(payload)
        hashes[name] = hashlib.sha256(payload).hexdigest()
    counts = {name: {d: _count(rows[name], d) for d in DOMAINS} for name in SPLITS}
    manifest = {
        "data": cfg.data.model_dump(mode="json"),
        "seed": cfg.train.seed,
        "dropped": dict(dropped),
        "counts": counts,
        "sha256": hashes,
    }
    (out / _MANIFEST).write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    log.info("prepared", rows={n: len(r) for n, r in rows.items()}, dropped=dict(dropped))
    return manifest


def _count(rows: list[dict], domain: str) -> dict[str, int]:
    labels = Counter(r["label"] for r in rows if r["domain"] == domain)
    return {"legitimate": labels[0], "fraud": labels[1]}


def _check_labels(rows: dict[str, list[dict]]) -> None:
    for name in SPLITS:
        for domain in DOMAINS:
            counts = _count(rows[name], domain)
            if not all(counts.values()):
                raise DataError(f"{domain}/{name} needs both labels, got {counts}")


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
    assert_no_leakage({name: {r["group"] for r in rows[name]} for name in SPLITS})
    digest = hashlib.sha256("".join(manifest["sha256"][n] for n in SPLITS).encode())
    return rows, digest.hexdigest()[:16]
