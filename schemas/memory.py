"""Conversation-memory response contract."""
from __future__ import annotations
from typing import Any
from pydantic import BaseModel, ConfigDict, Field

class MemoryResponse(BaseModel):
    """Immutable session snapshot returned by memory services."""
    model_config = ConfigDict(frozen=True)
    session_id: str
    turns: tuple[dict[str, Any], ...] = ()
    summary: str | None = None
