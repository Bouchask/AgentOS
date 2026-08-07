"""Shared API response envelopes."""
from __future__ import annotations
from typing import Any
from pydantic import BaseModel, ConfigDict, Field

class ErrorResponse(BaseModel):
    """Stable error representation that never includes an exception traceback."""
    model_config = ConfigDict(frozen=True)
    success: bool = False
    error: str
    code: str = "internal_error"
    request_id: str | None = None
    metadata: dict[str, Any] = Field(default_factory=dict)

class HealthResponse(BaseModel):
    """Aggregated component health for readiness and observability checks."""
    model_config = ConfigDict(frozen=True)
    status: str
    components: dict[str, Any] = Field(default_factory=dict)
    latency_ms: float = Field(default=0, ge=0)

class ValidationResponse(BaseModel):
    """Result of validating input without performing an action."""
    model_config = ConfigDict(frozen=True)
    valid: bool
    errors: tuple[str, ...] = ()
