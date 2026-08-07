"""Fable-to-LaTeX report service tests."""

import pytest
from types import SimpleNamespace
from services.report import PdfReportService


class FakeLLM:
    async def chat(self, prompt, *, model_name):
        assert "Model Context Protocol" in prompt
        return SimpleNamespace(success=True, model=model_name, content=r"\documentclass{article}\begin{document}MCP\end{document}")


class FakeMCP:
    async def execute_tool(self, name, arguments):
        assert name == "latex"
        return SimpleNamespace(success=True, output={"filename": arguments["filename"], "pdf_path": "/tmp/report.pdf"})


@pytest.mark.asyncio
async def test_report_service_uses_fable_and_compiles_latex() -> None:
    result = await PdfReportService(FakeLLM(), FakeMCP()).generate("Explain MCP architecture", filename="MCP architecture")
    assert result["model"] == "oroboroslabs/claude-fable-5Q"
    assert result["filename"] == "MCP-architecture"


@pytest.mark.asyncio
async def test_report_service_keeps_non_mcp_topics_focused() -> None:
    """React/JavaScript reports must not inherit the MCP-specific context."""
    class TopicLLM(FakeLLM):
        async def chat(self, prompt, *, model_name):
            assert "Stay strictly focused" in prompt
            assert "microcontroller" not in prompt
            return SimpleNamespace(success=True, model=model_name, content=r"\documentclass{article}\begin{document}React and JavaScript\end{document}")

    result = await PdfReportService(TopicLLM(), FakeMCP()).generate("Create a PDF report about React and JavaScript")
    assert "React" in result["latex_source"]


def test_report_service_extracts_latex_from_model_explanation() -> None:
    """Model prose and Markdown fences must not prevent compilation."""
    content = "Here is the report:\n```latex\n\\documentclass{article}\n\\begin{document}MCP\\end{document}\n```\n"
    extracted = PdfReportService._extract_latex(content)
    assert extracted.startswith("\\documentclass")
    assert extracted.endswith("\\end{document}")
