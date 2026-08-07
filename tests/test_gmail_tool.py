"""Tests for the guarded Gmail MCP capability."""

import pytest

from mcp.models import ToolRequest
from mcp.tools.gmail.server import GmailToolServer, UnconfiguredGmailProvider


@pytest.mark.asyncio
async def test_gmail_tool_is_discoverable_without_accessing_an_account():
    """Default Gmail execution is an explicit safe no-op, not a missing tool."""
    result = await GmailToolServer(UnconfiguredGmailProvider()).execute(
        ToolRequest(tool_name="gmail", arguments={"operation": "send", "to": "person@example.com"}, request_id="test")
    )

    assert result.success is True
    assert result.output["configured"] is False
    assert result.output["applied"] is False
    assert "OAuth" in result.output["message"]


@pytest.mark.asyncio
async def test_gmail_tool_rejects_unknown_operations():
    """Unknown operations fail validation before a provider is called."""
    result = await GmailToolServer().execute(ToolRequest(tool_name="gmail", arguments={"operation": "delete_all"}, request_id="test"))
    assert result.success is False
    assert "operation must be" in (result.error or "")
