"""Single builder for stable API response envelopes."""
from __future__ import annotations
from collections.abc import AsyncIterator
from typing import Any
from schemas.chat import ChatResponse
from schemas.response import ErrorResponse, HealthResponse
from schemas.tool import ToolResponse

class ResponseBuilder:
    """Normalize success, errors, streams, tools, and health without HTTP coupling."""
    @staticmethod
    def success(message: str, **kwargs: Any) -> ChatResponse: """Build a successful chat response."""; return ChatResponse(success=True, message=message, **kwargs)
    @staticmethod
    def error(error: str, *, code: str = "internal_error", request_id: str | None = None) -> ErrorResponse: """Build a safe client-facing error."""; return ErrorResponse(error=error, code=code, request_id=request_id)
    @staticmethod
    async def stream(chunks: AsyncIterator[str]) -> AsyncIterator[str]:
        """Pass through text chunks while preserving an async boundary."""
        async for chunk in chunks: yield chunk
    @staticmethod
    def tool(*, success: bool, tool_name: str, output: Any = None, error: str | None = None, **kwargs: Any) -> ToolResponse: """Build a tool envelope."""; return ToolResponse(success=success, tool_name=tool_name, output=output, error=error, **kwargs)
    @staticmethod
    def health(status: str, components: dict[str, Any], latency_ms: float) -> HealthResponse: """Build a health envelope."""; return HealthResponse(status=status, components=components, latency_ms=latency_ms)
