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
from services.memory import InMemoryConversationRepository, MemoryService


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
    orchestrator: Orchestrator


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
    memory = MemoryService(InMemoryConversationRepository())
    llm_manager = LLMManager(ollama_host=settings.ollama_url)
    prompt_engineer = PromptEngineer()
    planner = Planner()
    orchestrator = Orchestrator(
        llm_manager,
        planner,
        prompt_engineer,
        memory=memory,
        mcp_client=mcp_client,
    )
    return AgentRuntime(
        llm_manager=llm_manager,
        prompt_engineer=prompt_engineer,
        planner=planner,
        registry=registry,
        transport=transport,
        mcp_client=mcp_client,
        memory=memory,
        orchestrator=orchestrator,
    )
