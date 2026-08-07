"""Tests for the backend-to-agent composition adapter."""

from __future__ import annotations

import pytest

from backend.agent_runtime import build_agent_runtime
from config.settings import APISettings


@pytest.mark.asyncio
async def test_agent_runtime_connects_orchestrator_to_discovered_mcp_tools() -> None:
    """The published Orchestrator receives an MCP client with all local tools."""
    runtime = await build_agent_runtime(APISettings())

    assert runtime.orchestrator._mcp_client is runtime.mcp_client
    assert [tool.name for tool in await runtime.registry.list_tools()] == [
        "analysis",
        "filesystem",
        "gmail",
        "latex",
        "mongodb",
        "pdf",
        "search",
    ]
