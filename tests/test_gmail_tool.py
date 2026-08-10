"""Tests for the guarded Gmail MCP capability."""

import pytest

from mcp.models import ToolRequest
from mcp.tools.gmail.server import GmailSmtpProvider, GmailToolServer, UnconfiguredGmailProvider


@pytest.mark.asyncio
async def test_gmail_tool_is_discoverable_without_accessing_an_account():
    """Default Gmail execution is an explicit safe no-op, not a missing tool."""
    result = await GmailToolServer(UnconfiguredGmailProvider()).execute(
        ToolRequest(tool_name="gmail", arguments={"operation": "send", "to": "person@example.com", "subject": "Test", "body": "Hello"}, request_id="test")
    )

    assert result.success is True
    assert result.output["configured"] is False
    assert result.output["applied"] is False
    assert "OAuth" in result.output["message"]


@pytest.mark.asyncio
async def test_gmail_send_requires_complete_addressed_message():
    """A planner cannot accidentally send an empty or malformed email."""
    result = await GmailToolServer().execute(
        ToolRequest(tool_name="gmail", arguments={"operation": "send", "to": "not-an-address", "subject": "", "body": ""}, request_id="test")
    )
    assert result.success is False
    assert result.error


@pytest.mark.asyncio
async def test_gmail_refuses_to_claim_a_resume_is_attached_when_it_is_not():
    result = await GmailToolServer().execute(
        ToolRequest(tool_name="gmail", arguments={"operation": "send", "to": "person@example.com", "subject": "Resume", "body": "Please find it attached.", "require_attachment": True}, request_id="test")
    )
    assert result.success is False
    assert "attachment" in (result.error or "")


def test_smtp_provider_accepts_a_complete_app_password_configuration():
    provider = GmailSmtpProvider(host="smtp.gmail.com", port=465, username="sender@example.com", app_password="app-password")
    assert provider.name == "gmail_smtp"


@pytest.mark.asyncio
async def test_gmail_tool_rejects_unknown_operations():
    """Unknown operations fail validation before a provider is called."""
    result = await GmailToolServer().execute(ToolRequest(tool_name="gmail", arguments={"operation": "delete_all"}, request_id="test"))
    assert result.success is False
    assert "operation must be" in (result.error or "")
