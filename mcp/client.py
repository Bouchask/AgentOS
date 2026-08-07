"""Asynchronous MCP client with retry, timeout, and Orchestrator-compatible results."""

from __future__ import annotations

import logging
import time
import uuid
from collections.abc import Mapping
from typing import Any

from pydantic import BaseModel, Field

from .exceptions import MCPError, ToolNotFoundError, TransportError, ValidationError
from .models import HealthStatus, ToolHealth, ToolRequest, ToolResult
from .registry import ToolRegistry
from .transport import MCPTransport
from .utils import ensure_json_compatible, retry_async, with_timeout


class MCPClientConfig(BaseModel):
    """Operational policy for a single MCP client instance."""

    timeout_seconds: float = Field(default=15.0, gt=0, le=300)
    retry_attempts: int = Field(default=2, ge=1, le=5)
    retry_base_delay_seconds: float = Field(default=0.1, ge=0, le=10)


class MCPClient:
    """Execute named MCP capabilities through an injected transport.

    The client deliberately knows neither planner intent nor tool server logic.
    It validates request boundaries, applies operational policy, and converts
    domain failures into a structured ``ToolResult`` for the Orchestrator.
    """

    def __init__(
        self,
        registry: ToolRegistry,
        transport: MCPTransport,
        logger: logging.Logger | None = None,
        configuration: MCPClientConfig | Mapping[str, Any] | None = None,
    ) -> None:
        """Inject registry, transport, logging, and retry/timeout configuration."""
        self._registry = registry
        self._transport = transport
        self._logger = logger or logging.getLogger("mcp.client")
        self._config = self._coerce_configuration(configuration)

    async def execute_tool(self, tool_name: str, arguments: Mapping[str, Any] | None = None) -> ToolResult:
        """Execute one enabled tool and always return an Orchestrator-safe result.

        Args:
            tool_name: Registered logical capability name.
            arguments: JSON-compatible argument mapping.

        Returns:
            A success or failure ``ToolResult``; expected runtime failures do
            not escape into the Orchestrator's workflow.
        """
        request_id = str(uuid.uuid4())
        start = time.monotonic()
        try:
            request = ToolRequest(
                tool_name=tool_name,
                arguments=dict(arguments or {}),
                request_id=request_id,
                timeout_seconds=self._config.timeout_seconds,
            )
            ensure_json_compatible(request.arguments)
            # Resolve first to fail fast for disabled or unknown capabilities.
            await self._registry.get(request.tool_name)
            self._logger.info("MCP request | id=%s | tool=%s", request_id, tool_name)

            async def operation() -> ToolResult:
                return await with_timeout(
                    self._transport.execute(request), self._config.timeout_seconds
                )

            result = await retry_async(
                operation,
                attempts=self._config.retry_attempts,
                base_delay_seconds=self._config.retry_base_delay_seconds,
                retryable=(TransportError, TimeoutError),
            )
            self._logger.info(
                "MCP complete | id=%s | tool=%s | success=%s | latency=%.2fms",
                request_id, tool_name, result.success, (time.monotonic() - start) * 1_000,
            )
            return result
        except (ToolNotFoundError, ValidationError, MCPError, ValueError) as exc:
            self._logger.warning("MCP failure | id=%s | tool=%s | error=%s", request_id, tool_name, exc)
            return ToolResult(
                success=False,
                tool_name=tool_name,
                error=str(exc),
                request_id=request_id,
                latency_ms=(time.monotonic() - start) * 1_000,
            )
        except Exception as exc:  # Defensive barrier for unforeseen plugin errors.
            self._logger.exception("Unexpected MCP failure | id=%s | tool=%s", request_id, tool_name)
            return ToolResult(
                success=False,
                tool_name=tool_name,
                error=f"Unexpected MCP client error: {exc}",
                request_id=request_id,
                latency_ms=(time.monotonic() - start) * 1_000,
            )

    async def health_check(self) -> dict[str, Any]:
        """Return structured health for the client and its injected dependencies."""
        registry = await self._registry.health_check()
        transport = await self._transport.health_check()
        tools = await self._registry.tools_health()
        statuses = (registry.status, transport.status, *(tool.status for tool in tools))
        status = (
            HealthStatus.HEALTHY
            if statuses and all(item is HealthStatus.HEALTHY for item in statuses)
            else HealthStatus.DEGRADED
        )
        return {
            "status": status.value,
            "registry": registry.model_dump(mode="json"),
            "transport": transport.model_dump(mode="json"),
            "tools": [tool.model_dump(mode="json") for tool in tools],
        }

    @staticmethod
    def _coerce_configuration(configuration: MCPClientConfig | Mapping[str, Any] | None) -> MCPClientConfig:
        """Validate configuration supplied by an application composition root."""
        if configuration is None:
            return MCPClientConfig()
        if isinstance(configuration, MCPClientConfig):
            return configuration
        return MCPClientConfig.model_validate(configuration)
