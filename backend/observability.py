"""Lightweight metrics and audit seam compatible with OpenTelemetry later."""

from __future__ import annotations

import asyncio
import logging
import time
from collections import Counter
from typing import Any


class RequestObservability:
    """Collect process-local request counters while emitting structured audit events."""

    def __init__(self, logger: logging.Logger) -> None:
        """Inject the application logger; no global exporter is created."""
        self._logger = logger
        self._counts: Counter[str] = Counter()
        self._lock = asyncio.Lock()

    async def observe(self, method: str, path: str, status: int, latency_ms: float) -> None:
        """Record one request and emit a bounded audit event."""
        async with self._lock:
            self._counts[f"{method} {path} {status}"] += 1
        self._logger.info("http_request", extra={"method": method, "path": path, "status": status, "latency_ms": round(latency_ms, 2)})

    async def snapshot(self) -> dict[str, Any]:
        """Return a copy suitable for a metrics endpoint or OTEL exporter."""
        async with self._lock:
            return {"requests": dict(self._counts), "collected_at": time.time()}
