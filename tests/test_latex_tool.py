"""Tests for the local LaTeX MCP tool."""

from __future__ import annotations

import shutil
from pathlib import Path

import pytest

from mcp.models import ToolRequest
from mcp.tools.latex.server import LatexToolServer


@pytest.mark.asyncio
async def test_latex_tool_rejects_unsafe_filename(tmp_path: Path) -> None:
    """Artifact names cannot escape the configured output directory."""
    server = LatexToolServer(output_dir=tmp_path)
    result = await server.execute(ToolRequest(tool_name="latex", request_id="test", arguments={"source": "x", "filename": "../escape"}))
    assert result.success is False
    assert "filename" in (result.error or "")


@pytest.mark.asyncio
async def test_latex_tool_compiles_pdf_when_pdflatex_is_available(tmp_path: Path) -> None:
    """A minimal document produces a real PDF artifact when TeX is installed."""
    if shutil.which("pdflatex") is None:
        pytest.skip("pdflatex is not installed")
    server = LatexToolServer(output_dir=tmp_path)
    source = r"\documentclass{article}\begin{document}Hello MCP\end{document}"
    result = await server.execute(ToolRequest(tool_name="latex", request_id="test", arguments={"source": source, "filename": "hello"}))
    assert result.success is True
    pdf_path = Path(result.output["pdf_path"])
    assert pdf_path.is_file()
    assert pdf_path.read_bytes().startswith(b"%PDF")
