"""In-memory registry for MCP tools; registration only, never execution."""

from __future__ import annotations

import asyncio
import inspect
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from typing import Any

from .exceptions import RegistryError, ToolNotFoundError
from .models import HealthStatus, ToolHealth, ToolInfo, ToolRequest, ToolResult


ToolHandler = Callable[[ToolRequest], Awaitable[ToolResult]]
ToolHealthChecker = Callable[[], Awaitable[ToolHealth]]


@dataclass(frozen=True, slots=True)
class RegisteredTool:
    """Private registry entry pairing public metadata with an injected handler."""

    info: ToolInfo
    handler: ToolHandler
    health_checker: ToolHealthChecker | None = None


class ToolRegistry:
    """Concurrency-safe tool catalogue and capability policy boundary.

    The registry stores handlers but never invokes them.  Local execution is
    the transport's responsibility, preserving a clean discovery/routing split.
    """

    def __init__(self) -> None:
        """Create an empty registry with a lock for plugin-safe mutation."""
        self._tools: dict[str, RegisteredTool] = {}
        self._lock = asyncio.Lock()

    async def register(
        self,
        info: ToolInfo,
        handler: ToolHandler,
        *,
        health_checker: ToolHealthChecker | None = None,
        replace: bool = False,
    ) -> None:
        """Register one validated, asynchronous tool handler.

        Raises:
            RegistryError: If name is duplicate or a supplied callback is invalid.
        """
        if not callable(handler) or not inspect.iscoroutinefunction(handler):
            raise RegistryError(f"Tool '{info.name}' handler must be an async callable")
        if health_checker is not None and (
            not callable(health_checker) or not inspect.iscoroutinefunction(health_checker)
        ):
            raise RegistryError(f"Tool '{info.name}' health checker must be an async callable")
        async with self._lock:
            if info.name in self._tools and not replace:
                raise RegistryError(f"Tool '{info.name}' is already registered")
            self._tools[info.name] = RegisteredTool(info, handler, health_checker)

    async def unregister(self, name: str) -> None:
        """Remove a known tool registration.

        Raises:
            ToolNotFoundError: If the tool is not registered.
        """
        async with self._lock:
            if name not in self._tools:
                raise ToolNotFoundError(f"Tool '{name}' is not registered")
            del self._tools[name]

    async def get(self, name: str, *, include_disabled: bool = False) -> ToolInfo:
        """Return public metadata for a registered, enabled tool."""
        return (await self._entry(name, include_disabled=include_disabled)).info

    async def get_handler(self, name: str) -> ToolHandler:
        """Return an enabled handler for use by an injected transport only."""
        return (await self._entry(name)).handler

    async def list_tools(self, *, include_disabled: bool = False) -> list[ToolInfo]:
        """List registered metadata in deterministic tool-name order."""
        async with self._lock:
            entries = list(self._tools.values())
        return [entry.info for entry in sorted(entries, key=lambda item: item.info.name) if include_disabled or entry.info.enabled]

    async def set_enabled(self, name: str, enabled: bool) -> ToolInfo:
        """Enable or disable resolution without mutating server implementation."""
        async with self._lock:
            entry = self._tools.get(name)
            if entry is None:
                raise ToolNotFoundError(f"Tool '{name}' is not registered")
            info = entry.info.model_copy(update={"enabled": enabled})
            self._tools[name] = RegisteredTool(info, entry.handler, entry.health_checker)
            return info

    async def health_check(self) -> ToolHealth:
        """Return registry health based on its local registration state."""
        tools = await self.list_tools(include_disabled=True)
        enabled_count = sum(tool.enabled for tool in tools)
        return ToolHealth(
            name="registry",
            status=HealthStatus.HEALTHY,
            metadata={"registered_tools": len(tools), "enabled_tools": enabled_count},
        )

    async def tool_health(self, name: str) -> ToolHealth:
        """Return health reported by one registered server without executing it.

        A tool that does not provide a health callback is still discoverable,
        but its operational state is unknown rather than silently assumed.
        """
        entry = await self._entry(name, include_disabled=True)
        if not entry.info.enabled:
            return ToolHealth(name=name, status=HealthStatus.DISABLED)
        if entry.health_checker is None:
            return ToolHealth(
                name=name,
                status=HealthStatus.DEGRADED,
                message="Tool does not expose a health check.",
            )
        try:
            return await entry.health_checker()
        except Exception as exc:
            return ToolHealth(name=name, status=HealthStatus.UNHEALTHY, message=str(exc))

    async def tools_health(self) -> list[ToolHealth]:
        """Collect registered-server health in deterministic name order."""
        names = [tool.name for tool in await self.list_tools(include_disabled=True)]
        return await asyncio.gather(*(self.tool_health(name) for name in names))

    async def _entry(self, name: str, *, include_disabled: bool = False) -> RegisteredTool:
        """Resolve an entry under lock and enforce enabled-state policy."""
        async with self._lock:
            entry = self._tools.get(name)
        if entry is None:
            raise ToolNotFoundError(f"Tool '{name}' was not found")
        if not include_disabled and not entry.info.enabled:
            raise ToolNotFoundError(f"Tool '{name}' is disabled")
        return entry
