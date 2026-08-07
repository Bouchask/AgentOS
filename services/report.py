"""Fable-powered report drafting and MCP LaTeX compilation service."""

from __future__ import annotations

import re
import uuid
from typing import Any


class PdfReportService:
    """Turn a natural-language report request into a safe PDF artifact.

    Fable is used only for document drafting. Compilation remains the LaTeX
    MCP tool's responsibility, preserving the provider/tool boundary.
    """

    def __init__(self, llm_manager: Any, mcp_client: Any, *, model_name: str = "oroboroslabs/claude-fable-5Q") -> None:
        """Inject the existing LLM manager and MCP client; no network is created here."""
        self._llm_manager = llm_manager
        self._mcp_client = mcp_client
        self._model_name = model_name

    async def generate(self, request: str, *, filename: str | None = None) -> dict[str, Any]:
        """Draft, compile, and return a PDF artifact for a user report request."""
        if not isinstance(request, str) or not request.strip():
            raise ValueError("report request must be a non-empty string")
        mcp_context = (
            "The request mentions MCP. In this report MCP means Model Context Protocol "
            "for AI agents, never microcontroller peripheral chip.\n"
            if re.search(r"\bmcp\b|model context protocol", request, re.IGNORECASE)
            else "Stay strictly focused on the user's requested subject; do not introduce MCP or unrelated domains.\n"
        )
        prompt = (
            "Create a complete professional LaTeX report for the following request.\n"
            f"{mcp_context}"
            "Return only compilable LaTeX source beginning with \\documentclass and "
            "ending with \\end{document}. Use article class, clear sections, a table "
            "of contents, practical architecture details, and a conclusion.\n\n"
            f"User report request: {request.strip()}"
        )
        response = await self._llm_manager.chat(prompt, model_name=self._model_name)
        if not getattr(response, "success", False):
            raise RuntimeError(getattr(response, "error", "Fable report generation failed"))
        source = self._extract_latex(getattr(response, "content", ""))
        artifact_name = filename or f"mcp-agent-report-{uuid.uuid4().hex[:10]}"
        result = await self._mcp_client.execute_tool("latex", {"source": source, "filename": self._safe_filename(artifact_name)})
        if not result.success:
            raise RuntimeError(result.error or "LaTeX compilation failed")
        return {"model": self._model_name, "latex_source": source, **dict(result.output)}

    @staticmethod
    def _extract_latex(content: str) -> str:
        """Extract a complete LaTeX document from prose or Markdown fences.

        Local creative models often add a short introduction despite the
        prompt asking for source-only output.  Selecting the bounded document
        region is safer and more useful than rejecting an otherwise valid PDF.
        """
        source = content.strip()
        start = source.find("\\documentclass")
        end_marker = "\\end{document}"
        end = source.rfind(end_marker)
        if start < 0 or end < start:
            raise ValueError("Fable returned incomplete LaTeX source")
        return source[start : end + len(end_marker)].strip()

    @staticmethod
    def _safe_filename(value: str) -> str:
        """Convert a display name into the LaTeX tool's safe basename format."""
        normalized = re.sub(r"[^a-zA-Z0-9_-]+", "-", value).strip("-")[:80]
        return normalized or "mcp-agent-report"
