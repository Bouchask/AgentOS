"""End-to-end in-process tests for the agent, MCP, and memory pipeline.

The test intentionally uses real planning, prompt preparation, discovery,
registry, transport, and memory components.  The only fake is the LLM boundary,
which keeps the suite deterministic and independent of Ollama or any network.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import pytest
import pytest_asyncio

from agents.orchestrator import AgentRequest, Orchestrator
from agents.planner import Planner
from agents.prompt_engineer import PromptEngineer
from mcp.client import MCPClient
from mcp.discovery import discover_tools
from mcp.registry import ToolRegistry
from mcp.transport import LocalPythonTransport
from services.memory import InMemoryConversationRepository, MemoryService


@dataclass(slots=True)
class FakeLLMResponse:
    """Small response object satisfying the Orchestrator's structural LLM contract."""

    success: bool = True
    content: str = "Grounded final response"
    model: str = "test-model"
    error: str | None = None


class RecordingLLM:
    """Deterministic LLM boundary that records prompts for grounding assertions."""

    def __init__(self) -> None:
        self.calls: list[dict[str, Any]] = []

    async def chat(self, user_prompt: str, **kwargs: Any) -> FakeLLMResponse:
        self.calls.append({"user_prompt": user_prompt, **kwargs})
        return FakeLLMResponse()

    async def health_check(self) -> bool:
        return True


@pytest_asyncio.fixture
async def pipeline() -> tuple[Orchestrator, RecordingLLM, MemoryService]:
    """Compose the production in-process pipeline with deterministic outer dependencies."""
    registry = ToolRegistry()
    await discover_tools(registry)
    mcp_client = MCPClient(registry, LocalPythonTransport(registry))
    memory = MemoryService(InMemoryConversationRepository())
    llm = RecordingLLM()
    return Orchestrator(llm, Planner(), PromptEngineer(), memory=memory, mcp_client=mcp_client), llm, memory


@pytest.mark.asyncio
async def test_tool_pipeline_discovers_executes_and_grounds_the_final_answer(
    pipeline: tuple[Orchestrator, RecordingLLM, MemoryService],
) -> None:
    """A research request follows planner → MCP search → grounded LLM → memory."""
    orchestrator, llm, memory = pipeline

    response = await orchestrator.process(
        AgentRequest(
            message="Search for the latest Model Context Protocol information",
            user_id="user-1",
            session_id="session-1",
        )
    )

    assert response.success is True
    assert response.message == "Grounded final response"
    assert response.tool_used == "search"
    assert "[Tool 'search' result]" in llm.calls[0]["user_prompt"]
    assert "Demo search result" in llm.calls[0]["user_prompt"]
    assert (await memory.get_history("session-1"))[-1] == {"role": "assistant", "content": "Grounded final response"}


@pytest.mark.asyncio
async def test_direct_pipeline_skips_mcp_and_still_generates_a_response(
    pipeline: tuple[Orchestrator, RecordingLLM, MemoryService],
) -> None:
    """A direct prompt bypasses tools but otherwise uses the same pipeline."""
    orchestrator, llm, _ = pipeline

    response = await orchestrator.process(
        AgentRequest(message="Explain dependency injection", user_id="user-2", session_id="session-2")
    )

    assert response.success is True
    assert response.tool_used is None
    assert "[Tool '" not in llm.calls[0]["user_prompt"]
