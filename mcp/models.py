"""Typed value objects shared by MCP clients, transports, and tool servers."""

from __future__ import annotations

from enum import Enum
from typing import Any

from pydantic import BaseModel, ConfigDict, Field, field_validator


class HealthStatus(str, Enum):
    """Normalized health states used across all MCP components."""

    HEALTHY = "healthy"
    DEGRADED = "degraded"
    UNHEALTHY = "unhealthy"
    DISABLED = "disabled"


class TransportKind(str, Enum):
    """Transport types supported now or reserved for future adapters."""

    LOCAL = "local"
    STDIO = "stdio"
    SSE = "sse"
    HTTP = "http"


class ToolInfo(BaseModel):
    """Describes a registered capability without exposing its implementation.

    Attributes:
        name: Stable logical name used by planner and client requests.
        description: Human-readable capability description.
        input_schema: JSON-schema-like argument documentation.
        server_name: Owning server/plugin identity.
        version: Server-provided compatibility version.
        enabled: Whether the registry may resolve this tool.
        metadata: Extensible, non-secret operational metadata.
    """

    model_config = ConfigDict(frozen=True)

    name: str = Field(min_length=1, max_length=128, pattern=r"^[a-z][a-z0-9_-]*$")
    description: str = Field(min_length=1, max_length=2_000)
    input_schema: dict[str, Any] = Field(default_factory=dict)
    server_name: str = Field(default="local", min_length=1, max_length=128)
    version: str = Field(default="1.0.0", min_length=1, max_length=64)
    enabled: bool = True
    metadata: dict[str, Any] = Field(default_factory=dict)


class ToolRequest(BaseModel):
    """Validated request passed from a client to a transport.

    ``arguments`` remains JSON-compatible and bounded by the server; it never
    accepts executable code or a transport-specific command string.
    """

    model_config = ConfigDict(frozen=True)

    tool_name: str = Field(min_length=1, max_length=128, pattern=r"^[a-z][a-z0-9_-]*$")
    arguments: dict[str, Any] = Field(default_factory=dict)
    request_id: str = Field(min_length=1, max_length=128)
    timeout_seconds: float | None = Field(default=None, gt=0, le=300)
    metadata: dict[str, Any] = Field(default_factory=dict)


class ToolResult(BaseModel):
    """Transport-neutral result returned to the Orchestrator.

    The fields intentionally match the structural result contract already used
    by ``Orchestrator._execute_tool``: ``success``, ``output``, ``tool_name``,
    and ``error``.
    """

    model_config = ConfigDict(frozen=True)

    success: bool
    output: Any = None
    tool_name: str | None = None
    error: str | None = None
    request_id: str | None = None
    latency_ms: float = Field(default=0.0, ge=0.0)
    metadata: dict[str, Any] = Field(default_factory=dict)

    @field_validator("error")
    @classmethod
    def error_matches_success(cls, error: str | None, info: Any) -> str | None:
        """Keep error payloads meaningful without forcing servers to raise."""
        if info.data.get("success") and error:
            raise ValueError("successful tool results cannot contain an error")
        return error


class ToolHealth(BaseModel):
    """Structured health response for a tool or MCP component."""

    model_config = ConfigDict(frozen=True)

    name: str
    status: HealthStatus
    message: str | None = None
    latency_ms: float = Field(default=0.0, ge=0.0)
    metadata: dict[str, Any] = Field(default_factory=dict)


class ServerInfo(BaseModel):
    """Metadata for a discoverable MCP tool server/plugin."""

    model_config = ConfigDict(frozen=True)

    name: str = Field(min_length=1, max_length=128)
    version: str = Field(default="1.0.0", min_length=1, max_length=64)
    transport: TransportKind = TransportKind.LOCAL
    description: str = ""
    metadata: dict[str, Any] = Field(default_factory=dict)
