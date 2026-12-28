"""File writes that survive power loss, and a lock against running twice.

Renaming alone is not enough: after a power cut the new name can point at data that never reached
the disk. Everything here flushes the data first and renames second.
"""

import json
import os
import shutil
import time
import uuid
from contextlib import contextmanager
from pathlib import Path

from .errors import AlreadyRunningError
from .logs import EventLogger

log = EventLogger("files")
_REPLACE_ATTEMPTS = 8
_LOCK_WAIT_SECONDS = 45  # longer than a worker without its parent goes on


def write_durable(path: Path, data: bytes | str) -> None:
    """Afterwards ``path`` holds either all of ``data`` or, on any failure, what it held before."""
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    try:
        with temporary.open("wb") as handle:
            handle.write(data.encode("utf-8") if isinstance(data, str) else data)
            handle.flush()
            os.fsync(handle.fileno())
        replace(temporary, path)
    except OSError:
        remove(temporary)  # a full disk must not stay full because of us
        raise


def write_json(path: Path, value, **options) -> None:
    write_durable(path, json.dumps(value, indent=2, **options))


def read_json(path: Path) -> dict | None:
    """The object in ``path``, or None if it is missing or damaged."""
    try:
        value = json.loads(path.read_bytes())
    except (FileNotFoundError, ValueError):
        return None
    return value if isinstance(value, dict) else None


def replace(source: Path, target: Path) -> None:
    """Rename over ``target``. Windows refuses while a virus scanner or viewer has it open."""
    for attempt in range(_REPLACE_ATTEMPTS):
        try:
            os.replace(source, target)
            break
        except PermissionError:
            if attempt == _REPLACE_ATTEMPTS - 1:
                raise
            time.sleep(0.05 * 2**attempt)
    _sync_directory(target.parent)


def remove(path: Path) -> None:
    try:
        path.unlink(missing_ok=True)
    except OSError as exc:
        log.warning("could_not_remove", path=path, error=str(exc))


def set_aside(path: Path, reason: str) -> None:
    """Move a damaged file out of the way but keep it for inspection."""
    log.warning("damaged_file_set_aside", path=path, reason=reason)
    if path.exists():
        replace(path, path.with_name(path.name + ".damaged"))


def sync_tree(directory: Path) -> None:
    """Flush files that a library wrote without flushing."""
    for path in directory.rglob("*"):
        if path.is_file():
            with path.open("rb+") as handle:
                os.fsync(handle.fileno())
        elif path.is_dir():
            _sync_directory(path)
    _sync_directory(directory)


def swap_directory(staging: Path, target: Path) -> None:
    """Put a finished directory in place. The old one is only deleted once the new one is there."""
    sync_tree(staging)
    old = target.with_name(target.name + ".old")
    if target.exists():
        if old.exists():
            shutil.rmtree(old)
        replace(target, old)
    replace(staging, target)
    shutil.rmtree(old, ignore_errors=True)


def recover_directory(target: Path) -> None:
    """Undo a swap that was cut off between its two renames."""
    old = target.with_name(target.name + ".old")
    if old.exists() and not target.exists():
        log.warning("restored_previous_version", path=target)
        replace(old, target)


def _sync_directory(directory: Path) -> None:
    if os.name == "nt":  # directories cannot be flushed there; NTFS journals the rename
        return
    descriptor = os.open(directory, os.O_RDONLY)
    try:
        os.fsync(descriptor)
    except OSError:
        pass  # some network filesystems do not support it
    finally:
        os.close(descriptor)


@contextmanager
def exclusive_lock(path: Path):
    """Refuse to run twice on the same files.

    The operating system drops the lock when the process ends, however it ends, so a crash or a
    power cut never leaves a stale one. Data-loading workers of a killed process can hold it for a
    few seconds longer, hence the wait.
    """
    deadline = time.monotonic() + _LOCK_WAIT_SECONDS
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a+b") as handle:
        while True:
            try:
                _lock(handle)
                break
            except BlockingIOError as exc:
                if time.monotonic() >= deadline:
                    raise AlreadyRunningError(
                        f"Another process is already using {path}. Let it finish or stop it."
                    ) from exc
                time.sleep(0.5)
            except OSError as exc:
                log.warning("locking_not_supported", path=path, error=str(exc))
                break
        yield


def is_unlocked(path: Path) -> bool:
    """Has the process that held this lock ended? False if locks do not work here."""
    try:
        with path.open("a+b") as handle:
            _lock(handle)
            return True
    except OSError:  # includes BlockingIOError: still held
        return False


def set_owner(lock: Path) -> str:
    """Name a new owner of a held lock. Workers started for an earlier owner then stop.

    The lock alone would not tell them: a restarted parent may already hold it again.
    """
    owner = uuid.uuid4().hex
    write_json(lock.with_suffix(".json"), {"id": owner})
    return f"{owner}|{lock.resolve()}"


def owner_is_active(owner: str) -> bool:
    identifier, _, lock = owner.partition("|")
    current = read_json(Path(lock).with_suffix(".json"))
    return not is_unlocked(Path(lock)) and (current is None or current["id"] == identifier)


def _lock(handle) -> None:
    if os.name == "nt":
        import msvcrt

        handle.seek(0)
        try:
            msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
        except PermissionError as exc:
            raise BlockingIOError(str(exc)) from exc
    else:
        import fcntl

        fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
