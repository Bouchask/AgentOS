"""PDF preview/download route tests."""

import shutil
from pathlib import Path

import pytest

pytest.importorskip("fastapi")

from fastapi.testclient import TestClient

from backend.app import create_app
from backend.agent_runtime import build_agent_runtime
from config.settings import APISettings


@pytest.mark.asyncio
async def test_latex_artifact_can_be_previewed_and_downloaded(tmp_path: Path) -> None:
    """Compile one artifact, then verify both browser preview and download modes."""
    if shutil.which("pdflatex") is None:
        pytest.skip("pdflatex is not installed")
    runtime = await build_agent_runtime(APISettings())
    latex = await runtime.mcp_client.execute_tool("latex", {"filename": "api-test", "content": r"\section{API}Artifact preview test."})
    assert latex.success is True

    def factory(settings, logger):
        from backend.dependencies import BackendDependencies
        return BackendDependencies(settings, logger, runtime.llm_manager, runtime.prompt_engineer, runtime.planner, runtime.registry, runtime.transport, runtime.mcp_client, runtime.memory, runtime.orchestrator)

    with TestClient(create_app(APISettings(), dependency_factory=factory)) as client:
        preview = client.get("/tools/latex/artifacts/api-test.pdf")
        download = client.get("/tools/latex/artifacts/api-test.pdf?download=true")
    assert preview.status_code == 200
    assert preview.headers["content-type"].startswith("application/pdf")
    assert "inline" in preview.headers["content-disposition"]
    assert "attachment" in download.headers["content-disposition"]
