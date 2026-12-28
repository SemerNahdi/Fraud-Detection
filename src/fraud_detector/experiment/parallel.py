"""Train several runs of an experiment at the same time, each in a process of its own."""

import os
import subprocess
import time
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

from ..errors import TemporaryError
from ..files import set_owner
from ..hardware import Plan, available_memory
from ..logs import HEARTBEAT_VARIABLE, RUN_VARIABLE, EventLogger, heartbeat
from ..supervisor import (
    COMMAND,
    EXIT_STOPPED,
    EXIT_TEMPORARY,
    GRACE_SECONDS,
    OWNER_VARIABLE,
    POLL_SECONDS,
    StallWatch,
    progress,
)
from ..training.interrupt import GracefulStop, StopRequested, stop_point

log = EventLogger("experiment.parallel")
LOCK_NAME = "experiment.lock"
_WARM_UP_SECONDS = 90  # until a new process has claimed all of its memory


@dataclass
class _Worker:
    name: str
    slot: int
    process: subprocess.Popen
    watch: StallWatch
    before: frozenset  # the run's files at the start, to see whether it got anywhere
    started: float


def train_in_parallel(
    names: list[str],
    root: Path,
    settings: Path,
    plan: Plan,
    finished: Callable[[str], None],
    stall_minutes: float,
) -> None:
    """Start ``cli experiment --only <name>`` for every run, ``plan.workers`` at a time.

    The caller holds ``root/LOCK_NAME``. Runs that crash without getting anywhere are left
    out; the caller then runs them alone, with the whole computer to themselves.
    """
    lock = root / LOCK_NAME
    owner = set_owner(lock)
    waiting, workers = list(names), []
    log.info("parallel_started", runs=len(names), workers=plan.workers, threads=plan.threads)
    try:
        with GracefulStop():
            while waiting or workers:
                heartbeat()
                while waiting and len(workers) < plan.workers and _enough_memory(plan, workers):
                    slot = min(set(range(plan.workers)) - {w.slot for w in workers})
                    worker = _start(
                        waiting.pop(0), slot, root, settings, plan, owner, stall_minutes
                    )
                    workers.append(worker)
                stop_point()
                time.sleep(POLL_SECONDS)
                for worker in list(workers):
                    code = _check(worker)
                    if code is None:
                        continue
                    workers.remove(worker)
                    if code == 0:
                        finished(worker.name)
                    elif code == EXIT_STOPPED:
                        raise StopRequested
                    elif code == EXIT_TEMPORARY:
                        raise TemporaryError(f"{worker.name} could not go on; see the log above")
                    elif progress(root / worker.name) != worker.before:
                        log.warning("run_restarted", run=worker.name, exit_code=code)
                        waiting.insert(0, worker.name)
                    else:
                        log.warning("run_postponed", run=worker.name, exit_code=code)
    finally:
        _stop(workers, lock)


def _enough_memory(plan: Plan, workers: list[_Worker]) -> bool:
    """Whether one more fits now. One always starts: waiting would not free any memory."""
    if not workers:
        return True
    growing = sum(time.monotonic() - w.started < _WARM_UP_SECONDS for w in workers)
    return available_memory() >= plan.worker_bytes * (growing + 1)


def _start(
    name: str,
    slot: int,
    root: Path,
    settings: Path,
    plan: Plan,
    owner: str,
    stall_minutes: float,
) -> _Worker:
    directory = root / name
    directory.mkdir(parents=True, exist_ok=True)
    beat = directory / "heartbeat"
    beat.touch()
    process = subprocess.Popen(
        [*COMMAND, "--config", str(settings), "experiment", "--only", name],
        stdin=subprocess.DEVNULL,
        env={
            **os.environ,
            **plan.environment(slot),
            HEARTBEAT_VARIABLE: str(beat.resolve()),
            OWNER_VARIABLE: owner,
            RUN_VARIABLE: name,
        },
    )
    log.info("run_started", run=name, process=process.pid)
    watch = StallWatch(beat, stall_minutes * 60 / POLL_SECONDS)
    return _Worker(name, slot, process, watch, progress(directory), time.monotonic())


def _check(worker: _Worker) -> int | None:
    """The exit code, or None while it works. A process that stopped advancing is killed."""
    if (code := worker.process.poll()) is not None:
        return code
    if not worker.watch.stalled():
        return None
    log.warning("run_stalled_and_killed", run=worker.name)
    worker.process.kill()
    worker.process.wait()
    return 1


def _stop(workers: list[_Worker], lock: Path) -> None:
    """Let the workers save. They stop by themselves once the lock has another owner."""
    if not workers:
        return
    try:
        set_owner(lock)
        deadline = time.monotonic() + GRACE_SECONDS + 5
        for worker in workers:
            heartbeat()
            worker.process.wait(timeout=max(0.1, deadline - time.monotonic()))
    except subprocess.TimeoutExpired:
        pass
    finally:
        for worker in workers:
            if worker.process.poll() is None:
                worker.process.kill()
                worker.process.wait()
