"""Unit tests for the sandboxed PDF MCP capability."""

import pytest

from mcp.models import ToolRequest
from mcp.tools.pdf.server import PdfToolServer


class FakeExtractor:
    """Deterministic extractor double; no PDF binary dependency is required."""

    name = "fake"
    available = True

    async def extract(self, path, *, max_pages):
        return f"Extracted {path.name} ({max_pages} pages)"


@pytest.mark.asyncio
async def test_pdf_tool_extracts_only_sandboxed_files(tmp_path):
    """A valid relative PDF path returns bounded structured text."""
    source = tmp_path / "report.pdf"
    source.write_bytes(b"not parsed by the injected fake")
    server = PdfToolServer(root=tmp_path, extractor=FakeExtractor())

    result = await server.execute(ToolRequest(tool_name="pdf", arguments={"path": "report.pdf"}, request_id="test"))

    assert result.success is True
    assert result.output["path"] == "report.pdf"
    assert "Extracted report.pdf" in result.output["text"]


@pytest.mark.asyncio
async def test_pdf_tool_rejects_traversal_and_non_pdf_paths(tmp_path):
    """The server blocks path escape and extension confusion before extraction."""
    server = PdfToolServer(root=tmp_path, extractor=FakeExtractor())
    traversal = await server.execute(ToolRequest(tool_name="pdf", arguments={"path": "../secret.pdf"}, request_id="test"))
    text_file = await server.execute(ToolRequest(tool_name="pdf", arguments={"path": "notes.txt"}, request_id="test"))

    assert traversal.success is False
    assert "escapes" in (traversal.error or "")
    assert text_file.success is False
    assert ".pdf" in (text_file.error or "")
