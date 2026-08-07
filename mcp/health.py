"""Composable structured health checks for MCP infrastructure."""

from __future__ import annotations

import asyncio
import time
from collections.abc import Iterable
from typing import Any, Protocol

from .models import HealthStatus, ToolHealth


class HealthCheckable(Protocol):
    """Protocol shared by registry, transport, client adapters, and tool servers."""

    async def health_check(self) -> ToolHealth | dict[str, Any]:
        """Return a component health response."""


async def check_component(name: str, component: HealthCheckable) -> ToolHealth:
    """Normalize one component's health response and contain failures."""
    start = time.monotonic()
    try:
        result = await component.health_check()
        if isinstance(result, ToolHealth):
            return result.model_copy(update={"latency_ms": (time.monotonic() - start) * 1_000})
        status = HealthStatus(result.get("status", HealthStatus.UNHEALTHY.value))
        return ToolHealth(name=name, status=status, latency_ms=(time.monotonic() - start) * 1_000, metadata=result)
    except Exception as exc:
        return ToolHealth(name=name, status=HealthStatus.UNHEALTHY, message=str(exc), latency_ms=(time.monotonic() - start) * 1_000)


async def check_components(components: Iterable[tuple[str, HealthCheckable]]) -> dict[str, Any]:
    """Run independent checks concurrently and return an aggregate payload."""
    checks = [check_component(name, component) for name, component in components]
    results = await asyncio.gather(*checks)
    overall = HealthStatus.HEALTHY if all(item.status is HealthStatus.HEALTHY for item in results) else HealthStatus.DEGRADED
    return {"status": overall.value, "components": [item.model_dump() for item in results]}
