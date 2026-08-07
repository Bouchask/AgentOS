"""Tool-execution response contract."""
from __future__ import annotations
from typing import Any
from pydantic import BaseModel, ConfigDict, Field

class ToolResponse(BaseModel):
    """Normalized, transport-neutral representation of a tool result."""
    model_config = ConfigDict(frozen=True)
    success: bool
    tool_name: str
    output: Any = None
    error: str | None = None
    request_id: str | None = None
    latency_ms: float = Field(default=0, ge=0)
