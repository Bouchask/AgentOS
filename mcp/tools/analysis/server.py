"""Safe local text-analysis server with no model or network dependency."""

from __future__ import annotations

import re
from collections import Counter

from ...models import HealthStatus, ToolHealth, ToolInfo, ToolRequest, ToolResult


class AnalysisToolServer:
    """Provide simple summaries, keyword extraction, and text classification."""

    @property
    def info(self) -> ToolInfo:
        """Expose deterministic structured-text operations."""
        return ToolInfo(
            name="analysis",
            description="Analyze supplied text through deterministic local heuristics.",
            input_schema={"type": "object", "required": ["action", "text"], "properties": {"action": {"enum": ["summary", "keywords", "classify"]}, "text": {"type": "string", "minLength": 1}}},
            server_name="analysis",
            metadata={"implementation": "deterministic"},
        )

    async def execute(self, request: ToolRequest) -> ToolResult:
        """Analyze validated text without invoking an LLM or external service."""
        action, text = request.arguments.get("action"), request.arguments.get("text")
        if not isinstance(text, str) or not text.strip():
            return ToolResult(success=False, tool_name="analysis", error="'text' must be a non-empty string")
        if action == "summary":
            sentences = re.split(r"(?<=[.!?])\s+", text.strip())
            return ToolResult(success=True, tool_name="analysis", output={"summary": " ".join(sentences[:2]), "sentence_count": len(sentences)})
        if action == "keywords":
            words = re.findall(r"[A-Za-z][A-Za-z'-]{2,}", text.lower())
            ignored = {"the", "and", "for", "that", "with", "this", "from", "are", "was"}
            keywords = [word for word, _ in Counter(word for word in words if word not in ignored).most_common(10)]
            return ToolResult(success=True, tool_name="analysis", output={"keywords": keywords})
        if action == "classify":
            label = "question" if "?" in text else "instruction" if re.match(r"\s*(write|create|analyze|summarize)\b", text, re.I) else "statement"
            return ToolResult(success=True, tool_name="analysis", output={"classification": label})
        return ToolResult(success=False, tool_name="analysis", error="action must be summary, keywords, or classify")

    async def health_check(self) -> ToolHealth:
        """Report local deterministic analysis availability."""
        return ToolHealth(name="analysis", status=HealthStatus.HEALTHY)


def create_server() -> AnalysisToolServer:
    """Factory used by automatic MCP discovery."""
    return AnalysisToolServer()
