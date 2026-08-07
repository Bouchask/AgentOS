"""Plugin-safe automatic discovery of local MCP tool servers."""

from __future__ import annotations

import importlib
import inspect
import pkgutil
from collections.abc import Iterable
from typing import Protocol, runtime_checkable

from .exceptions import DiscoveryError
from .models import ServerInfo, ToolHealth, ToolInfo, ToolRequest, ToolResult
from .registry import ToolRegistry


@runtime_checkable
class ToolServer(Protocol):
    """Minimal server factory product required by local MCP discovery."""

    @property
    def info(self) -> ToolInfo:
        """Return immutable public tool metadata."""

    async def execute(self, request: ToolRequest) -> ToolResult:
        """Handle one validated request without relying on global state."""

    async def health_check(self) -> ToolHealth:
        """Return local server health."""


async def discover_tools(registry: ToolRegistry, package: str = "mcp.tools") -> list[ToolInfo]:
    """Import each ``*.server`` module and register its ``create_server`` product.

    Args:
        registry: Catalogue receiving discovered tools.
        package: Namespace package containing plugin subpackages.

    Returns:
        Metadata for registered tools, sorted by discovery module name.

    Raises:
        DiscoveryError: If a candidate module lacks a valid server factory.
    """
    try:
        tools_package = importlib.import_module(package)
        package_paths = tools_package.__path__
    except Exception as exc:
        raise DiscoveryError(f"Cannot import MCP tools package '{package}': {exc}") from exc
    # ``iter_modules`` sees only immediate children (e.g. ``mcp.tools.search``).
    # Tool servers live one level below their plugin package, so recursive
    # discovery is required for the documented ``tools/<plugin>/server.py`` layout.
    modules = sorted(
        item.name
        for item in pkgutil.walk_packages(package_paths, f"{package}.")
        if item.name.endswith(".server")
    )
    discovered: list[ToolInfo] = []
    for module_name in modules:
        try:
            module = importlib.import_module(module_name)
            factory = getattr(module, "create_server", None)
            if not callable(factory):
                raise TypeError("missing callable create_server factory")
            server = factory()
            if inspect.isawaitable(server) or not isinstance(server, ToolServer):
                raise TypeError("factory must return a ToolServer synchronously")
            if not inspect.iscoroutinefunction(server.execute):
                raise TypeError("ToolServer.execute must be async")
            if not inspect.iscoroutinefunction(server.health_check):
                raise TypeError("ToolServer.health_check must be async")
            await registry.register(
                server.info,
                server.execute,
                health_checker=server.health_check,
            )
            discovered.append(server.info)
        except Exception as exc:
            raise DiscoveryError(f"Failed to discover '{module_name}': {exc}") from exc
    return discovered


async def discover_server_health(servers: Iterable[ToolServer]) -> list[ToolHealth]:
    """Collect per-server health without coupling registry metadata to execution."""
    return [await server.health_check() for server in servers]
