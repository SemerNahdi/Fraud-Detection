"""Keep a long command running: restart it after crashes and hangs until it finishes.

The work happens in a child process, because some failures (a lost GPU, a segmentation fault, the
system killing a process for memory) cannot be repaired from inside. Restarting is cheap: the child
continues from its last checkpoint.
"""

import os
import signal
import subprocess
import sys
import threading
import time
from pathlib import Path

from .errors import TrainingError
from .files import exclusive_lock, owner_is_active, set_owner
from .logs import HEARTBEAT_VARIABLE, EventLogger
from .training.interrupt import request_stop

log = EventLogger("supervisor")

EXIT_PERMANENT, EXIT_TEMPORARY, EXIT_STOPPED = 2, 75, 130
COMMAND = [sys.executable, "-m", "fraud_detector.cli"]
POLL_SECONDS = 1.0
_BACKOFF_SECONDS = (5, 15, 60, 120, 300, 600)
# Crashes in a row without a single new checkpoint. Temporary problems do not count.
_MAX_FRUITLESS = 6
STALL_MINUTES = 30  # without any progress, after which a process counts as hung
_LOCK_NAME = "supervisor.lock"
OWNER_VARIABLE = "FRAUD_DETECTOR_OWNER"
# To finish and save a training step, which takes seconds on a CPU.
GRACE_SECONDS = 30


class StallWatch:
    """Notices when a process stops touching its heartbeat file.

    Counted in polls, not clock time: a computer waking from sleep must not look stalled.
    """

    def __init__(self, beat: Path, polls: float):
        self._beat, self._polls = beat, polls
        self._silent, self._last = 0, None

    def stalled(self) -> bool:
        """Call once per poll. True after ``polls`` of them in a row without a beat."""
        try:
            current = self._beat.stat().st_mtime_ns
        except OSError:
            current = self._last
        self._silent = 0 if current != self._last else self._silent + 1
        self._last = current
        return self._silent >= self._polls


def supervise(arguments: list[str], directory: Path, stall_minutes: float) -> int:
    """Run ``python -m fraud_detector.cli <arguments>`` until it ends for good; its exit code.

    Output is appended to ``directory/log.jsonl`` by the child itself and only copied to the
    screen here, so a closed terminal or a dropped SSH session cannot break the run.
    """
    with exclusive_lock(directory / _LOCK_NAME):
        owner = set_owner(directory / _LOCK_NAME)
        return _supervise(arguments, directory, stall_minutes, owner)


def follow_parent() -> None:
    """In a child: stop when the parent was killed, so the next start finds the way free."""
    owner = os.environ.get(OWNER_VARIABLE)
    if not owner:
        return

    def watch():
        while owner_is_active(owner):
            time.sleep(2)
        log.warning("parent_gone_or_stopping")
        request_stop()  # like Ctrl+C: saves the current step first
        time.sleep(GRACE_SECONDS)
        os._exit(EXIT_STOPPED)

    threading.Thread(target=watch, daemon=True).start()


def _supervise(arguments: list[str], directory: Path, stall_minutes: float, owner: str) -> int:
    if hasattr(signal, "SIGHUP"):
        signal.signal(signal.SIGHUP, signal.SIG_IGN)  # inherited by the child
    child: subprocess.Popen | None = None
    stopping = False

    def stop(number, _frame):
        nonlocal stopping
        stopping = True
        # Ctrl+C reaches the child by itself, but a service manager may signal only this process.
        if number == signal.SIGTERM and child and os.name != "nt":
            child.send_signal(number)

    for name in ("SIGINT", "SIGTERM", "SIGBREAK"):
        if hasattr(signal, name):
            signal.signal(getattr(signal, name), stop)

    log_path, beat = directory / "log.jsonl", directory / "heartbeat"
    failures = crashes = 0  # failures include outages and set the delay; only crashes end the job
    while True:
        before = progress(directory)
        beat.touch()
        with log_path.open("ab") as output:
            position = output.seek(0, os.SEEK_END)
            child = subprocess.Popen(
                [*COMMAND, *arguments],
                stdin=subprocess.DEVNULL,
                stdout=output,
                stderr=subprocess.STDOUT,
                env={
                    **os.environ,
                    HEARTBEAT_VARIABLE: str(beat.resolve()),
                    OWNER_VARIABLE: owner,
                },
            )
        code = _watch(child, beat, log_path, position, stall_minutes * 60)
        if code == 0:
            return 0
        if stopping or code == EXIT_STOPPED:
            log.info("stopped", hint="run the same command again to continue")
            return EXIT_STOPPED
        if code == EXIT_PERMANENT:
            return code

        if progress(directory) != before:
            failures = crashes = 0
        failures += 1
        crashes += code != EXIT_TEMPORARY
        if crashes >= _MAX_FRUITLESS:
            raise TrainingError(
                f"Gave up after {crashes} crashes in a row without progress; the reason is at "
                f"the end of {log_path}. Finished work is kept: run the same command to retry."
            )
        delay = _BACKOFF_SECONDS[min(failures, len(_BACKOFF_SECONDS)) - 1]
        log.warning("restarting", exit_code=code, failures=failures, in_seconds=delay)
        waited = 0.0
        while waited < delay and not stopping:
            time.sleep(min(POLL_SECONDS, delay - waited))
            waited += POLL_SECONDS
        if stopping:
            return EXIT_STOPPED


def _watch(child, beat: Path, log_path: Path, position: int, stall_seconds: float) -> int:
    """Wait for the child, copying its output to the screen. Kill it if it stops advancing."""
    watch = StallWatch(beat, stall_seconds / POLL_SECONDS)
    while True:
        code = child.poll()
        position = _echo(log_path, position)
        if code is not None:
            return code
        time.sleep(POLL_SECONDS)
        if watch.stalled():
            log.warning("stalled_and_killed", minutes=round(stall_seconds / 60, 1))
            child.kill()
            child.wait()
            _echo(log_path, position)
            return 1


def _echo(path: Path, position: int) -> int:
    try:
        with path.open("rb") as handle:
            handle.seek(position)
            data = handle.read()
    except OSError:
        return position
    try:
        sys.stderr.write(data.decode("utf-8", errors="replace"))
        sys.stderr.flush()
    except (OSError, ValueError):
        pass  # the terminal is gone; the log file has everything
    return position + len(data)


def progress(directory: Path) -> frozenset:
    """Changes whenever a checkpoint or a finished result reaches the disk."""
    found = set()
    for pattern in ("last.pt", "*.npz", "bundle.json", "manifest.json"):
        for path in directory.rglob(pattern):
            try:
                found.add((str(path), path.stat().st_mtime_ns))
            except OSError:
                pass
    return frozenset(found)
