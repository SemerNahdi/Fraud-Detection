"""Structured logging: one JSON object per line on stderr. Never log message text."""

import json
import logging
import sys
from datetime import datetime, timezone

_ROOT = "fraud_detector"


class JsonFormatter(logging.Formatter):
    def format(self, record: logging.LogRecord) -> str:
        payload = {
            "ts": datetime.fromtimestamp(record.created, timezone.utc).isoformat(),
            "level": record.levelname.lower(),
            "logger": record.name,
            "event": record.getMessage(),
            **getattr(record, "fields", {}),
        }
        if record.exc_info:
            payload["exception"] = self.formatException(record.exc_info)
        return json.dumps(payload, default=str)


class EventLogger:
    def __init__(self, name: str):
        self._logger = logging.getLogger(f"{_ROOT}.{name}")

    def info(self, event: str, **fields) -> None:
        self._logger.info(event, extra={"fields": fields})

    def warning(self, event: str, **fields) -> None:
        self._logger.warning(event, extra={"fields": fields})

    def exception(self, event: str, **fields) -> None:
        self._logger.exception(event, extra={"fields": fields})


def configure_logging(level: str = "INFO") -> None:
    logger = logging.getLogger(_ROOT)
    handler = logging.StreamHandler(sys.stderr)
    handler.setFormatter(JsonFormatter())
    logger.handlers[:] = [handler]
    logger.setLevel(level)
    logger.propagate = False
