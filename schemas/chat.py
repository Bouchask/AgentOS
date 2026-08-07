"""Public chat API contracts."""
from __future__ import annotations
from typing import Any
from pydantic import BaseModel, ConfigDict, Field

class ChatRequest(BaseModel):
    """Validated input for one user conversation turn."""
    model_config = ConfigDict(frozen=True, extra="forbid")
    message: str = Field(min_length=1, max_length=100_000)
    user_id: str = Field(min_length=1, max_length=256)
    session_id: str = Field(min_length=1, max_length=256)
    stream: bool = False
    metadata: dict[str, Any] = Field(default_factory=dict)

class ChatResponse(BaseModel):
    """Normalized result returned after an orchestration turn."""
    model_config = ConfigDict(frozen=True)
    success: bool
    message: str = ""
    request_id: str | None = None
    model: str | None = None
    tool_used: str | None = None
    latency_ms: float = Field(default=0, ge=0)
    metadata: dict[str, Any] = Field(default_factory=dict)
    error: str | None = None
