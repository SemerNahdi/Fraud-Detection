"""Atomic, resumable stage checkpoints holding only what the stage trains."""

import os
from pathlib import Path

import torch

from ..errors import TrainingError


def save_checkpoint(path: Path, state: dict) -> None:
    """Write then rename, so an interrupted save never destroys the previous checkpoint."""
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".tmp")
    torch.save(state, temporary)
    os.replace(temporary, path)


def load_checkpoint(path: Path, fingerprint: str) -> dict | None:
    """The checkpoint, or None if there is none. A checkpoint from another setup is an error."""
    if not path.exists():
        return None
    try:
        state = torch.load(path, map_location="cpu", weights_only=True)
    except Exception as exc:  # torch raises several unrelated types for a corrupt file
        raise TrainingError(f"Cannot read checkpoint {path}: {exc}") from exc
    if state.get("fingerprint") != fingerprint:
        raise TrainingError(
            f"{path} was made with different data, settings or upstream weights. "
            "Train with --restart to discard it."
        )
    return state
