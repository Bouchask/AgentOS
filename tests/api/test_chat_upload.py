"""Multipart PDF chat endpoint tests."""

from types import SimpleNamespace

import pytest

pytest.importorskip("fastapi")

from backend.app import create_app
from mcp.models import ToolResult


class FakeMcpClient:
    """Return deterministic extracted text through the MCP client boundary."""

    async def execute_tool(self, tool_name, arguments):
        assert tool_name == "pdf"
        assert arguments["path"].startswith(".mcp_uploads/")
        return ToolResult(success=True, tool_name="pdf", output={"text": "Candidate: Yahya Bouchak. Python, MCP, AI."}, request_id="pdf-test")


class FakeOrchestrator:
    """Capture the enriched AgentRequest sent after PDF extraction."""

    def __init__(self):
        self.requests = []

    async def process(self, request):
        self.requests.append(request)
        return SimpleNamespace(success=True, message="Resume analyzed", model="test-model", tool_used="pdf", latency=0.01, metadata={}, error=None)


class FakeLlm:
    """Lifecycle-safe model placeholder."""

    async def shutdown(self):
        return None


def make_dependencies(settings, logger):
    """Build only the lifecycle collaborators required by this endpoint."""
    orchestrator = FakeOrchestrator()
    return SimpleNamespace(
        settings=settings,
        logger=logger,
        llm_manager=FakeLlm(),
        mcp_client=FakeMcpClient(),
        orchestrator=orchestrator,
        report_service=None,
        captured_orchestrator=orchestrator,
    )


def test_pdf_upload_extracts_and_sends_context_to_orchestrator():
    """A PDF upload is temporary and its extracted text reaches the normal agent path."""
    from fastapi.testclient import TestClient

    dependencies = {}

    def factory(settings, logger):
        value = make_dependencies(settings, logger)
        dependencies["value"] = value
        return value

    with TestClient(create_app(dependency_factory=factory)) as client:
        response = client.post(
            "/chat/upload",
            data={"message": "Summarize this resume", "user_id": "user-1", "session_id": "resume-session"},
            files={"file": ("resume.pdf", b"%PDF-1.7 fake body", "application/pdf")},
        )

    assert response.status_code == 200
    assert response.json()["data"]["attachment"]["filename"] == "resume.pdf"
    request = dependencies["value"].captured_orchestrator.requests[0]
    assert "Candidate: Yahya Bouchak" in request.message
    assert request.session_id == "local:resume-session"


def test_pdf_upload_rejects_non_pdf_files():
    """The endpoint rejects files by extension before invoking the agent."""
    from fastapi.testclient import TestClient

    with TestClient(create_app(dependency_factory=make_dependencies)) as client:
        response = client.post(
            "/chat/upload",
            data={"session_id": "resume-session"},
            files={"file": ("resume.txt", b"plain text", "text/plain")},
        )

    assert response.status_code == 200
    assert response.json()["error"]["code"] == "invalid_pdf_upload"
