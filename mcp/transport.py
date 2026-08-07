"""Transport abstractions for local and future remote MCP communication."""

from __future__ import annotations

import time
from abc import ABC, abstractmethod

from .exceptions import TransportError
from .models import HealthStatus, ToolHealth, ToolRequest, ToolResult, TransportKind
from .registry import ToolRegistry
from .utils import ensure_json_compatible


class MCPTransport(ABC):
    """Abstract communication boundary; transports contain no tool policy."""

    kind: TransportKind

    @abstractmethod
    async def execute(self, request: ToolRequest) -> ToolResult:
        """Send a validated request and return a transport-neutral result."""

    @abstractmethod
    async def health_check(self) -> ToolHealth:
        """Return communication-layer health without invoking business tools."""


class LocalPythonTransport(MCPTransport):
    """Safe in-process transport for built-in tools and deterministic tests.

    It resolves a handler from a registry and invokes it, but does not make
    routing decisions, alter arguments, or know individual tool implementations.
    """

    kind = TransportKind.LOCAL

    def __init__(self, registry: ToolRegistry) -> None:
        """Inject the registry used solely for handler resolution."""
        self._registry = registry

    async def execute(self, request: ToolRequest) -> ToolResult:
        """Invoke an enabled local handler with JSON-safe request data.

        Raises:
            TransportError: If a handler returns an invalid or mismatched result.
            ToolNotFoundError: Propagated from the registry for unknown tools.
        """
        start = time.monotonic()
        ensure_json_compatible(request.arguments)
        handler = await self._registry.get_handler(request.tool_name)
        try:
            result = await handler(request)
        except Exception as exc:
            raise TransportError(f"Local transport failed for '{request.tool_name}': {exc}") from exc
        if not isinstance(result, ToolResult):
            raise TransportError(f"Tool '{request.tool_name}' returned an invalid result type")
        if result.tool_name not in {None, request.tool_name}:
            raise TransportError("Tool result name does not match its request")
        ensure_json_compatible(result.output)
        return result.model_copy(
            update={
                "tool_name": request.tool_name,
                "request_id": request.request_id,
                "latency_ms": (time.monotonic() - start) * 1_000,
            }
        )

    async def health_check(self) -> ToolHealth:
        """Delegate local availability reporting to the injected registry."""
        registry_health = await self._registry.health_check()
        return ToolHealth(
            name="local_transport",
            status=registry_health.status,
            metadata=registry_health.metadata,
        )


class UnsupportedRemoteTransport(MCPTransport):
    """Explicit placeholder for STDIO, SSE, and HTTP implementations.

    A composition root can inject an official MCP SDK adapter later.  Failing
    explicitly avoids silently treating remote capability requests as local.
    """

    def __init__(self, kind: TransportKind) -> None:
        """Create a named future transport placeholder."""
        if kind is TransportKind.LOCAL:
            raise ValueError("use LocalPythonTransport for local execution")
        self.kind = kind

    async def execute(self, request: ToolRequest) -> ToolResult:
        """Reject execution until a concrete remote transport is configured."""
        raise TransportError(f"{self.kind.value} transport is not configured")

    async def health_check(self) -> ToolHealth:
        """Report an unconfigured remote transport without making a network call."""
        return ToolHealth(
            name=f"{self.kind.value}_transport",
            status=HealthStatus.UNHEALTHY,
            message="Transport adapter is not configured.",
        )
