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

    async def generate(self, request: str, *, filename: str | None = None, context: str | None = None) -> dict[str, Any]:
        """Draft, compile, and return a PDF artifact for a user report request."""
        if not isinstance(request, str) or not request.strip():
            raise ValueError("report request must be a non-empty string")
        mcp_context = (
            "The request mentions MCP. In this report MCP means Model Context Protocol "
            "for AI agents, never microcontroller peripheral chip.\n"
            if re.search(r"\bmcp\b|model context protocol", request, re.IGNORECASE)
            else "Stay strictly focused on the user's requested subject; do not introduce MCP or unrelated domains.\n"
        )
        artifact_name = filename or f"mcp-agent-report-{uuid.uuid4().hex[:10]}"
        if context and context.strip():
            return await self._generate_resume(
                request.strip(), context.strip(), self._safe_filename(artifact_name), mcp_context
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
        result = await self._mcp_client.execute_tool("latex", {"source": source, "filename": self._safe_filename(artifact_name)})
        if not result.success:
            raise RuntimeError(result.error or "LaTeX compilation failed")
        return {"model": self._model_name, "latex_source": source, **dict(result.output)}

    async def _generate_resume(self, request: str, context: str, filename: str, mcp_context: str) -> dict[str, Any]:
        """Generate a factual resume from memory, then verify and compile it."""
        facts_prompt = (
            "Extract only factual candidate information from the conversation below. "
            "Return a concise structured profile: name, headline, summary, experience, "
            "education, skills, projects, languages, contact details. Never invent missing data.\n\n"
            f"Conversation context:\n{context[:80_000]}"
        )
        facts_response = await self._llm_manager.chat(facts_prompt, model_name="deepseek-r1:8b")
        if not getattr(facts_response, "success", False):
            raise RuntimeError(getattr(facts_response, "error", "Resume fact extraction failed"))
        facts = str(getattr(facts_response, "content", "")).strip()
        if not facts:
            raise RuntimeError("Resume fact extraction returned no content")

        last_error = "Resume LaTeX generation failed"
        for attempt in range(2):
            latex_prompt = (
                "Create a modern, one-to-two-page professional resume in compilable LaTeX.\n"
                "Use article class with conservative packages available in TeX Live. "
                "Do not use external images, custom fonts, shell escape, or undefined commands. "
                "Do not write a generic template or placeholder text. Use only the factual profile below. "
                "Return only source from \\documentclass through \\end{document}; a table of contents is forbidden.\n"
                f"{mcp_context}\nFactual profile:\n{facts}"
                + (f"\nPrevious compilation issue: {last_error}. Generate a new document from zero." if attempt else "")
            )
            response = await self._llm_manager.chat(latex_prompt, model_name=self._model_name)
            if not getattr(response, "success", False):
                last_error = str(getattr(response, "error", last_error))
                continue
            try:
                source = self._extract_latex(str(getattr(response, "content", "")))
                self._validate_resume_source(source)
                await self._verify_latex(source)
            except (ValueError, RuntimeError) as exc:
                last_error = str(exc)
                continue
            result = await self._mcp_client.execute_tool("latex", {"source": source, "filename": filename})
            if result.success:
                return {"model": self._model_name, "latex_source": source, **dict(result.output)}
            last_error = result.error or "LaTeX compilation failed"
        raise RuntimeError(last_error)

    async def _verify_latex(self, source: str) -> None:
        """Ask the reasoning model for a second-pass validity check."""
        response = await self._llm_manager.chat(
            "Verify this LaTeX resume for compilability, factual placeholders, and undefined commands. "
            "Reply with exactly VALID or INVALID followed by one short reason.\n\n" + source[:100_000],
            model_name="deepseek-r1:8b",
        )
        if not getattr(response, "success", False):
            raise RuntimeError(getattr(response, "error", "LaTeX verification failed"))
        verdict = str(getattr(response, "content", "")).strip().upper()
        if verdict.startswith("INVALID"):
            raise ValueError("DeepSeek verifier rejected the generated LaTeX")

    @staticmethod
    def _validate_resume_source(source: str) -> None:
        """Reject generic templates and structurally incomplete documents."""
        if source.count("\\begin{") != source.count("\\end{") or "\\begin{document}" not in source:
            raise ValueError("Generated resume has unbalanced LaTeX environments")
        if re.search(r"\b(?:lorem ipsum|this section introduces|your name|company name|template for creating)\b", source, re.I):
            raise ValueError("Generated resume contains generic placeholder content")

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
