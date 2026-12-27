"""Hugging Face downloads that wait out a lost connection."""

import threading
import time
from collections.abc import Callable
from contextlib import contextmanager
from typing import TypeVar

from .errors import TemporaryError
from .logs import EventLogger, heartbeat

log = EventLogger("network")
T = TypeVar("T")
_DELAYS = (2, 5, 15, 30, 60)
_HTTP_LIBRARIES = ("httpx", "httpcore", "requests", "urllib3")
_CONNECTION_WORDS = ("Connect", "Timeout", "Protocol", "Network", "Read", "Chunked", "SSL")


def is_connection_problem(error: BaseException | None) -> bool:
    """Would the same request probably work later? Looks through the chain of causes."""
    seen = set()
    while error is not None and id(error) not in seen:
        seen.add(id(error))
        response = getattr(error, "response", None)
        status = getattr(response, "status_code", None)
        if status is not None:
            return status in (408, 429) or status >= 500
        kind = type(error)
        if isinstance(error, (ConnectionError, TimeoutError)) or (
            kind.__name__ in ("LocalEntryNotFoundError", "OfflineModeIsEnabled", "gaierror")
            or kind.__module__.startswith(_HTTP_LIBRARIES)
            and any(word in kind.__name__ for word in _CONNECTION_WORDS)
        ):
            return True
        error = error.__cause__ or error.__context__
    return False


@contextmanager
def _alive(seconds: float = 30):
    """A slow download is not a hang. A dead one ends by itself: see the package's __init__."""
    finished = threading.Event()

    def beat():
        while not finished.wait(seconds):
            heartbeat()

    threading.Thread(target=beat, daemon=True).start()
    try:
        yield
    finally:
        finished.set()


def with_retries(action: Callable[[], T], what: str) -> T:
    """Retry connection problems for about two minutes, then raise TemporaryError.

    Any other error is raised at once.
    """
    for delay in (*_DELAYS, None):
        try:
            with _alive():
                return action()
        except Exception as exc:  # the hub client raises many unrelated types
            if not is_connection_problem(exc):
                raise
            if delay is None:
                raise TemporaryError(f"No connection while fetching {what}: {exc}") from exc
            log.warning("connection_problem", what=what, retry_in=delay, error=str(exc)[:300])
            time.sleep(delay)
    raise AssertionError("unreachable")
