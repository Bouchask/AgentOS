"""Dependency-injectable structured logging helpers."""
from __future__ import annotations
import json, logging
from typing import Any

class JsonFormatter(logging.Formatter):
    """Format log records as machine-readable JSON without mutating records."""
    def format(self, record: logging.LogRecord) -> str:
        payload: dict[str, Any] = {"level": record.levelname, "logger": record.name, "message": record.getMessage()}
        for key in ("request_id", "correlation_id"):
            if hasattr(record, key): payload[key] = getattr(record, key)
        return json.dumps(payload, default=str)

def configure_logger(name: str, level: str = "INFO", *, json_output: bool = True) -> logging.Logger:
    """Create a named logger once; callers retain control over its lifetime."""
    logger = logging.getLogger(name); logger.setLevel(level); logger.propagate = False
    if not logger.handlers:
        handler = logging.StreamHandler()
        if json_output: handler.setFormatter(JsonFormatter())
        logger.addHandler(handler)
    return logger
