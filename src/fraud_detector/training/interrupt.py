"""Turn Ctrl+C and shutdown signals into 'save, then stop'."""

import _thread
import signal
import threading

from ..logs import EventLogger

log = EventLogger("training.interrupt")
_active: "GracefulStop | None" = None


class StopRequested(KeyboardInterrupt):
    """Raised after progress was saved. Not an Exception, so nothing mistakes it for a failure."""


class GracefulStop:
    """While active, the first signal only sets ``requested``. A second one stops at once."""

    def __init__(self):
        self.requested = False
        self._previous = {}

    def __enter__(self) -> "GracefulStop":
        global _active
        _active = self
        if threading.current_thread() is threading.main_thread():
            # SIGBREAK is what Windows sends when the console window closes.
            for name in ("SIGINT", "SIGTERM", "SIGBREAK"):
                if number := getattr(signal, name, None):
                    self._previous[number] = signal.signal(number, self._handle)
        return self

    def _handle(self, number, _frame) -> None:
        if self.requested:
            raise KeyboardInterrupt
        self.requested = True
        log.warning("stopping_after_save", signal=signal.Signals(number).name)

    def __exit__(self, *_) -> None:
        global _active
        _active = None
        for number, handler in self._previous.items():
            signal.signal(number, handler)


def stop_point() -> None:
    """End here if a stop was requested. For long work that has nothing new to save."""
    if _active and _active.requested:
        raise StopRequested


def request_stop() -> None:
    """Ask this process to stop, from another thread. Never counts as a second Ctrl+C."""
    if _active:
        _active.requested = True
    else:
        _thread.interrupt_main()
