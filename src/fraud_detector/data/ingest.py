"""Download and strictly validate raw DIFrauD JSONL files."""

import json
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path

from ..config import DOMAINS, SPLITS, DataConfig
from ..errors import DataError
from ..logs import EventLogger

log = EventLogger("data.ingest")


@dataclass(slots=True)
class Example:
    text: str
    label: int
    domain: str
    source_split: str
    # Optional real-world entity (sender, speaker, thread). Rows sharing one never straddle splits.
    entity: str | None = None


def download_raw(cfg: DataConfig, raw_dir: Path) -> None:
    from huggingface_hub import snapshot_download

    try:
        snapshot_download(
            cfg.dataset_repo,
            repo_type="dataset",
            revision=cfg.dataset_revision,
            allow_patterns=[f"{d}/*.jsonl" for d in DOMAINS],
            local_dir=raw_dir,
        )
    except Exception as exc:  # the hub client raises many unrelated types
        raise DataError(f"Could not download {cfg.dataset_repo}: {exc}") from exc
    log.info("downloaded", repo=cfg.dataset_repo, revision=cfg.dataset_revision, path=raw_dir)


def _parse(line: str, domain: str, split: str) -> Example:
    row = json.loads(line)
    if not isinstance(row, dict):
        raise ValueError("row is not a JSON object")
    text, label, entity = row.get("text"), row.get("label"), row.get("group_id")
    if not isinstance(text, str):
        raise ValueError("'text' must be a string")
    if type(label) is not int or label not in (0, 1):
        raise ValueError(f"'label' must be 0 or 1, got {label!r}")
    return Example(text, label, domain, split, None if entity is None else str(entity))


def _read_file(path: Path, domain: str, split: str) -> Iterator[Example]:
    problems = []
    with path.open(encoding="utf-8") as handle:
        for number, line in enumerate(handle, 1):
            if not line.strip():
                continue
            try:
                yield _parse(line, domain, split)
            except ValueError as exc:  # includes json.JSONDecodeError
                problems.append(f"{path}:{number}: {exc}")
    if problems:
        shown = "\n".join(problems[:10])
        raise DataError(f"{len(problems)} invalid rows in {path}. First ones:\n{shown}")


def load_raw(raw_dir: Path) -> list[Example]:
    """Load every domain. A missing file is an error: skipping it would shift the task."""
    files = [(raw_dir / d / f"{s}.jsonl", d, s) for d in DOMAINS for s in SPLITS]
    missing = [str(path) for path, _, _ in files if not path.is_file()]
    if missing:
        raise DataError("Missing raw files (run `download` first):\n" + "\n".join(missing))
    examples = [ex for path, d, s in files for ex in _read_file(path, d, s)]
    log.info("raw_loaded", rows=len(examples), domains=len(DOMAINS))
    return examples
