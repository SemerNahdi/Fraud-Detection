"""Stage checkpoints that survive power loss, disk errors and damaged files.

A file is a marker, the SHA-256 of the rest, and a ``torch.save`` payload. The previous checkpoint
is kept next to the current one, so there is always something to fall back to.
"""

import hashlib
import io
from pathlib import Path

import torch

from ..errors import TrainingError
from ..files import replace, set_aside, write_durable
from ..logs import EventLogger

log = EventLogger("training.checkpoint")
_MARKER = b"FRAUDCKPT3"
_HEADER = len(_MARKER) + 32


def previous(path: Path) -> Path:
    return path.with_name("previous-" + path.name)


def save_checkpoint(path: Path, state: dict) -> None:
    buffer = io.BytesIO()
    torch.save(state, buffer)
    payload = buffer.getvalue()
    # Written in full under a third name first: at every moment one complete file exists.
    fresh = path.with_name("new-" + path.name)
    write_durable(fresh, _MARKER + hashlib.sha256(payload).digest() + payload)
    if path.exists():
        replace(path, previous(path))
    replace(fresh, path)


def read_checkpoint(path: Path) -> dict:
    """The verified content. Raises ValueError if the file is damaged."""
    data = path.read_bytes()
    payload = data[_HEADER:]
    if data[:_HEADER] != _MARKER + hashlib.sha256(payload).digest():
        raise ValueError("checksum does not match")
    return torch.load(io.BytesIO(payload), map_location="cpu", weights_only=True)


def load_checkpoint(path: Path, settings: str, upstream: str) -> dict | None:
    """The newest usable checkpoint, or None to start the stage from the beginning.

    ``settings`` identifies the data and hyperparameters: a mismatch is the user's to resolve.
    ``upstream`` identifies the shared weights a domain stage builds on: if those had to be
    trained again, this stage is simply out of date and is redone.
    """
    # The unfinished rename of an interrupted save is the newest of the three.
    for candidate in (path.with_name("new-" + path.name), path, previous(path)):
        if not candidate.exists():
            continue
        try:
            state = read_checkpoint(candidate)
        except ValueError as exc:
            set_aside(candidate, str(exc))
            continue
        if state["settings"] != settings:
            raise TrainingError(
                f"{candidate} was made with different data or settings. Use the original "
                "settings, or train with --restart to discard it."
            )
        if state["upstream"] != upstream:
            log.warning("checkpoint_out_of_date", path=candidate)
            continue
        if candidate != path:
            log.warning("using_other_checkpoint", path=candidate)
        return state
    return None
