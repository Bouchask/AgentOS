"""Composition adapter connecting the HTTP backend to the agent-layer packages."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from agents.llm_manager import LLMManager
from agents.orchestrator import Orchestrator
from agents.planner import Planner
from agents.prompt_engineer import PromptEngineer
from config.settings import APISettings
from mcp.client import MCPClient
from mcp.discovery import discover_tools
from mcp.registry import ToolRegistry
from mcp.transport import LocalPythonTransport
from services.memory import MemoryService
from services.persistence import SQLiteConversationRepository
from services.report import PdfReportService
from services.fallback import ModelFallbackClient
from services.attachments import SessionAttachmentStore


@dataclass(frozen=True, slots=True)
class AgentRuntime:
    """Fully wired agent collaborators published only after MCP discovery succeeds."""

    llm_manager: LLMManager
    prompt_engineer: PromptEngineer
    planner: Planner
    registry: ToolRegistry
    transport: LocalPythonTransport
    mcp_client: MCPClient
    memory: MemoryService
    attachment_store: SessionAttachmentStore
    orchestrator: Orchestrator
    report_service: PdfReportService


async def build_agent_runtime(settings: APISettings) -> AgentRuntime:
    """Create the complete agent runtime in dependency order.

    Tool discovery precedes ``Orchestrator`` construction so the published
    client is usable from the first accepted request.  This function owns
    composition only; planning, tool execution, and generation remain in their
    dedicated packages.
    """
    registry = ToolRegistry()
    await discover_tools(registry)
    transport = LocalPythonTransport(registry)
    mcp_client = MCPClient(registry, transport)
    # SQLite gives the API durable local sessions without requiring Redis or
    # MongoDB.  The repository remains injectable, so tests can still use the
    # in-memory implementation and deployments can select a remote backend.
    memory = MemoryService(SQLiteConversationRepository(settings.sqlite_path))
    attachment_store = SessionAttachmentStore()
    llm_manager = LLMManager(ollama_host=settings.ollama_url)
    prompt_engineer = PromptEngineer()
    planner = Planner()
    resilient_llm = ModelFallbackClient(llm_manager)
    orchestrator = Orchestrator(
        resilient_llm,
        planner,
        prompt_engineer,
        memory=memory,
        mcp_client=mcp_client,
        attachment_store=attachment_store,
    )
    report_service = PdfReportService(llm_manager, mcp_client)
    return AgentRuntime(
        llm_manager=resilient_llm,
        prompt_engineer=prompt_engineer,
        planner=planner,
        registry=registry,
        transport=transport,
        mcp_client=mcp_client,
        memory=memory,
        attachment_store=attachment_store,
        orchestrator=orchestrator,
        report_service=report_service,
    )
