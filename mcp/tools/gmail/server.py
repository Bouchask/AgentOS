"""Gmail-shaped MCP server that never accesses an account without OAuth."""

from __future__ import annotations

import base64
import os
import re
import smtplib
from email.message import EmailMessage
from typing import Any, Protocol

from ...models import HealthStatus, ToolHealth, ToolInfo, ToolRequest, ToolResult


class GmailProvider(Protocol):
    """Provider boundary for Google Gmail API or another mail backend."""

    @property
    def name(self) -> str:
        """Return a provider identifier for metadata."""

    async def execute(self, operation: str, arguments: dict[str, Any]) -> dict[str, Any]:
        """Execute an authorized mail operation."""


class UnconfiguredGmailProvider:
    """Safe local provider used until OAuth credentials are explicitly wired."""

    @property
    def name(self) -> str:
        """Identify the non-network provider."""
        return "mock"

    async def execute(self, operation: str, arguments: dict[str, Any]) -> dict[str, Any]:
        """Return a truthful no-op response without touching a mailbox."""
        del arguments
        return {
            "configured": False,
            "operation": operation,
            "applied": False,
            "messages": [],
            "message": "Gmail OAuth is not configured; no external mailbox was accessed.",
        }


class GmailApiProvider:
    """Small Gmail REST adapter authenticated with an explicitly supplied OAuth token.

    Token acquisition deliberately remains outside the agent: operators create an
    OAuth token with Gmail's ``gmail.send`` scope and expose it only as an
    environment variable.  This keeps credentials out of prompts, tool inputs,
    logs, and the database.
    """

    _endpoint = "https://gmail.googleapis.com/gmail/v1/users/me/messages/send"

    def __init__(self, access_token: str) -> None:
        if not access_token.strip():
            raise ValueError("Gmail access token must be non-empty")
        self._access_token = access_token

    @property
    def name(self) -> str:
        return "gmail_api"

    async def execute(self, operation: str, arguments: dict[str, Any]) -> dict[str, Any]:
        if operation != "send":
            raise RuntimeError("The configured Gmail API provider currently supports send only")
        message = self._build_message(arguments)
        raw = base64.urlsafe_b64encode(message.as_bytes()).decode("ascii").rstrip("=")
        import httpx

        async with httpx.AsyncClient(timeout=20.0) as client:
            response = await client.post(
                self._endpoint,
                headers={"Authorization": f"Bearer {self._access_token}"},
                json={"raw": raw},
            )
            response.raise_for_status()
            payload = response.json()
        return {
            "configured": True,
            "operation": "send",
            "applied": True,
            "message": "Email sent through Gmail.",
            "message_id": payload.get("id"),
            "thread_id": payload.get("threadId"),
        }

    @staticmethod
    def _build_message(arguments: dict[str, Any]) -> EmailMessage:
        message = EmailMessage()
        message["To"] = str(arguments["to"]).strip()
        message["Subject"] = str(arguments["subject"]).strip()
        message.set_content(str(arguments["body"]).strip())
        for attachment in arguments.get("attachments", []):
            try:
                content = base64.b64decode(attachment["content_base64"], validate=True)
            except Exception as exc:
                raise ValueError("attachment content_base64 is invalid") from exc
            mime_type = attachment.get("mime_type", "application/octet-stream")
            maintype, _, subtype = mime_type.partition("/")
            if not maintype or not subtype:
                raise ValueError("attachment mime_type must be a valid MIME type")
            message.add_attachment(content, maintype=maintype, subtype=subtype, filename=attachment["filename"])
        return message


class GmailSmtpProvider:
    """Gmail SMTP provider for an account protected by a Google app password."""

    def __init__(self, *, host: str, port: int, username: str, app_password: str) -> None:
        if not host.strip() or not username.strip() or not app_password.strip() or not 1 <= port <= 65535:
            raise ValueError("Gmail SMTP configuration is incomplete")
        self._host, self._port = host, port
        self._username, self._app_password = username, app_password

    @property
    def name(self) -> str:
        return "gmail_smtp"

    async def execute(self, operation: str, arguments: dict[str, Any]) -> dict[str, Any]:
        if operation != "send":
            raise RuntimeError("The configured Gmail SMTP provider currently supports send only")
        message = GmailApiProvider._build_message(arguments)
        message["From"] = self._username

        def send() -> None:
            to_addr = str(arguments["to"]).strip()
            if self._port == 465:
                with smtplib.SMTP_SSL(self._host, self._port, timeout=20) as client:
                    client.login(self._username, self._app_password)
                    client.send_message(message, from_addr=self._username, to_addrs=[to_addr])
            else:
                with smtplib.SMTP(self._host, self._port, timeout=20) as client:
                    client.starttls()
                    client.login(self._username, self._app_password)
                    client.send_message(message, from_addr=self._username, to_addrs=[to_addr])

        import asyncio
        await asyncio.to_thread(send)
        return {"configured": True, "operation": "send", "applied": True, "message": "Email sent through Gmail SMTP."}


class GmailToolServer:
    """Validate Gmail-shaped operations and delegate to an injected provider."""

    _operations = {"search", "read", "send", "draft"}

    def __init__(self, provider: GmailProvider | None = None) -> None:
        """Configure a provider; defaults to a safe non-network implementation."""
        self._provider = provider or UnconfiguredGmailProvider()

    @property
    def info(self) -> ToolInfo:
        """Expose the operation contract without exposing credentials."""
        return ToolInfo(
            name="gmail",
            description="Search, read, draft, or send Gmail through an authorized provider.",
            input_schema={
                "type": "object",
                "required": ["operation"],
                "properties": {
                    "operation": {"enum": sorted(self._operations)},
                    "query": {"type": "string", "maxLength": 4_000},
                    "to": {"type": "string", "maxLength": 320},
                    "subject": {"type": "string", "maxLength": 500},
                    "body": {"type": "string", "maxLength": 20_000},
                    "attachments": {"type": "array", "maxItems": 3},
                },
            },
            server_name="gmail",
            metadata={"provider": self._provider.name, "oauth_required": True, "mutations_enabled": self._provider.name != "mock"},
        )

    async def execute(self, request: ToolRequest) -> ToolResult:
        """Validate an operation and return a safe structured provider result."""
        operation = request.arguments.get("operation")
        if operation not in self._operations:
            return ToolResult(success=False, tool_name="gmail", error="operation must be search, read, draft, or send")
        if operation in {"search", "read"} and request.arguments.get("query") is not None and not isinstance(request.arguments.get("query"), str):
            return ToolResult(success=False, tool_name="gmail", error="query must be a string")
        if operation in {"send", "draft"}:
            for field in ("to", "subject", "body"):
                value = request.arguments.get(field)
                if not isinstance(value, str) or not value.strip() or len(value) > {"to": 320, "subject": 500, "body": 20_000}[field]:
                    return ToolResult(success=False, tool_name="gmail", error=f"{field} must be a non-empty bounded string")
            if not re.fullmatch(r"[^\s@]+@[^\s@]+\.[^\s@]+", request.arguments["to"].strip()):
                return ToolResult(success=False, tool_name="gmail", error="to must be a valid email address")
            attachments = request.arguments.get("attachments", [])
            if not isinstance(attachments, list) or len(attachments) > 3:
                return ToolResult(success=False, tool_name="gmail", error="attachments must contain at most three files")
            if request.arguments.get("require_attachment") is True and not attachments:
                return ToolResult(success=False, tool_name="gmail", error="This email requests a resume/CV attachment; select the PDF in the same message before sending.")
            for attachment in attachments:
                if not isinstance(attachment, dict) or not all(isinstance(attachment.get(field), str) and attachment[field] for field in ("filename", "mime_type", "content_base64")):
                    return ToolResult(success=False, tool_name="gmail", error="each attachment requires filename, mime_type, and content_base64")
                if len(attachment["content_base64"]) > 14_000_000:
                    return ToolResult(success=False, tool_name="gmail", error="attachment exceeds the 10 MB limit")
        try:
            output = await self._provider.execute(operation, dict(request.arguments))
            return ToolResult(success=True, tool_name="gmail", output=output, metadata={"provider": self._provider.name})
        except Exception as exc:
            return ToolResult(success=False, tool_name="gmail", error=f"Gmail provider failed: {exc}", metadata={"provider": self._provider.name})

    async def health_check(self) -> ToolHealth:
        """Expose degraded status until an OAuth-backed provider is configured."""
        configured = self._provider.name != "mock"
        return ToolHealth(name="gmail", status=HealthStatus.HEALTHY if configured else HealthStatus.DEGRADED, message=None if configured else "Gmail OAuth provider is not configured.", metadata={"provider": self._provider.name, "oauth_required": True})


def create_server() -> GmailToolServer:
    """Enable SMTP or Gmail API sends only through explicit environment opt-in."""
    # MCP discovery happens outside Pydantic settings, so load the project
    # .env here as well. ``override=False`` preserves explicitly exported
    # deployment secrets over local development values.
    try:
        from dotenv import load_dotenv
        load_dotenv(override=False)
    except ImportError:  # pragma: no cover - python-dotenv is a project dependency
        pass
    enabled = os.getenv("GMAIL_SEND_ENABLED", "false").strip().lower() in {"1", "true", "yes", "on"}
    token = os.getenv("GMAIL_ACCESS_TOKEN", "").strip()
    transport = os.getenv("GMAIL_TRANSPORT", "oauth").strip().lower()
    if not enabled:
        return GmailToolServer()
    if transport == "smtp":
        return GmailToolServer(GmailSmtpProvider(
            host=os.getenv("GMAIL_SMTP_SERVER", "smtp.gmail.com"),
            port=int(os.getenv("GMAIL_SMTP_PORT", "465")),
            username=os.getenv("GMAIL_USER", ""),
            app_password=os.getenv("GMAIL_APP_PASSWORD", ""),
        ))
    return GmailToolServer(GmailApiProvider(token)) if token else GmailToolServer()
