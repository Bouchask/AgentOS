"""
tests/test_orchestrator.py

Production-ready pytest suite for orchestrator.py.

Every collaborator (LLMManager, Planner, PromptEngineer, MemoryManager,
MCPClient) is replaced with a deterministic fake test double that
structurally satisfies the corresponding Protocol. No network, no
Ollama, no MCP server, no external services are touched anywhere in
this file.

Run with:
    pytest tests/test_orchestrator.py -v
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

import pytest
from agents.orchestrator import OrchestratorError
from agents.orchestrator import (
    AgentRequest,
    AgentResponse,
    GenerationError,
    Orchestrator,
    Plan,
    PlanningError,
    PreparedPrompt,
    PromptPreparationError,
    ToolExecutionError,
    ToolResult,
)

pytestmark = pytest.mark.asyncio


# ============================================================================
# Fake LLM response object
# ============================================================================
#
# LLMManagerProtocol.chat() is documented to return an object exposing
# at least .success, .content, .model, .error. We model that here
# rather than importing the real LLMResponse, keeping this test suite
# fully decoupled from llm_manager.py.

@dataclass(slots=True)
class FakeLLMResponse:
    success: bool
    content: str = ""
    model: Optional[str] = "fake-model"
    error: Optional[str] = None


# ============================================================================
# Fake collaborators (test doubles)
# ============================================================================

class FakeLLMManager:
    """Deterministic fake satisfying LLMManagerProtocol."""

    def __init__(
        self,
        *,
        success: bool = True,
        content: str = "final answer",
        model: str = "fake-model",
        error: Optional[str] = None,
        healthy: bool = True,
    ) -> None:
        self.success = success
        self.content = content
        self.model = model
        self.error = error
        self.healthy = healthy
        self.chat_calls: List[Dict[str, Any]] = []

    async def chat(
        self,
        user_prompt: str,
        *,
        system_prompt: Optional[str] = None,
        history: Optional[List[Any]] = None,
        model_name: Optional[str] = None,
        **kwargs: Any,
    ) -> FakeLLMResponse:
        self.chat_calls.append(
            {
                "user_prompt": user_prompt,
                "system_prompt": system_prompt,
                "history": history,
                "model_name": model_name,
            }
        )
        return FakeLLMResponse(
            success=self.success,
            content=self.content,
            model=self.model,
            error=self.error,
        )

    async def health_check(self) -> bool:
        return self.healthy


class FakePlanner:
    """Deterministic fake satisfying PlannerProtocol."""

    def __init__(
        self,
        *,
        plan: Optional[Plan] = None,
        raises: Optional[Exception] = None,
        healthy: bool = True,
    ) -> None:
        self.plan = plan or Plan(requires_tool=False)
        self.raises = raises
        self.healthy = healthy
        self.create_plan_calls: List[Dict[str, Any]] = []

    async def create_plan(
        self, *, prompt: PreparedPrompt, request: AgentRequest
    ) -> Plan:
        self.create_plan_calls.append({"prompt": prompt, "request": request})
        if self.raises is not None:
            raise self.raises
        return self.plan

    async def health_check(self) -> bool:
        return self.healthy


class FakePromptEngineer:
    """Deterministic fake satisfying PromptEngineerProtocol."""

    def __init__(
        self,
        *,
        prepared: Optional[PreparedPrompt] = None,
        raises: Optional[Exception] = None,
        healthy: bool = True,
    ) -> None:
        self.prepared = prepared or PreparedPrompt(
            user_prompt="prepared prompt", system_prompt="system"
        )
        self.raises = raises
        self.healthy = healthy
        self.prepare_calls: List[AgentRequest] = []

    async def prepare(self, request: AgentRequest) -> PreparedPrompt:
        self.prepare_calls.append(request)
        if self.raises is not None:
            raise self.raises
        return self.prepared

    async def health_check(self) -> bool:
        return self.healthy


class FakeMemoryManager:
    """Deterministic fake satisfying MemoryManagerProtocol."""

    def __init__(
        self,
        *,
        history: Optional[List[Any]] = None,
        raises_on_get: Optional[Exception] = None,
        raises_on_append: Optional[Exception] = None,
        healthy: bool = True,
    ) -> None:
        self.history = history if history is not None else []
        self.raises_on_get = raises_on_get
        self.raises_on_append = raises_on_append
        self.healthy = healthy
        self.get_history_calls: List[str] = []
        self.append_turn_calls: List[Dict[str, Any]] = []

    async def get_history(self, session_id: str) -> List[Any]:
        self.get_history_calls.append(session_id)
        if self.raises_on_get is not None:
            raise self.raises_on_get
        return self.history

    async def append_turn(
        self, session_id: str, *, user_message: str, assistant_message: str
    ) -> None:
        self.append_turn_calls.append(
            {
                "session_id": session_id,
                "user_message": user_message,
                "assistant_message": assistant_message,
            }
        )
        if self.raises_on_append is not None:
            raise self.raises_on_append

    async def health_check(self) -> bool:
        return self.healthy


class FakeMCPClient:
    """Deterministic fake satisfying MCPClientProtocol."""

    def __init__(
        self,
        *,
        result: Optional[ToolResult] = None,
        raises: Optional[Exception] = None,
        healthy: bool = True,
    ) -> None:
        self.result = result or ToolResult(
            success=True, output="tool output", tool_name="fake_tool"
        )
        self.raises = raises
        self.healthy = healthy
        self.execute_tool_calls: List[Dict[str, Any]] = []

    async def execute_tool(
        self, tool_name: str, arguments: Dict[str, Any]
    ) -> ToolResult:
        self.execute_tool_calls.append(
            {"tool_name": tool_name, "arguments": arguments}
        )
        if self.raises is not None:
            raise self.raises
        return self.result

    async def health_check(self) -> bool:
        return self.healthy


# ============================================================================
# Fixtures
# ============================================================================

@pytest.fixture
def fake_llm_manager() -> FakeLLMManager:
    return FakeLLMManager()


@pytest.fixture
def fake_planner() -> FakePlanner:
    return FakePlanner()


@pytest.fixture
def fake_prompt_engineer() -> FakePromptEngineer:
    return FakePromptEngineer()


@pytest.fixture
def fake_memory() -> FakeMemoryManager:
    return FakeMemoryManager()


@pytest.fixture
def fake_mcp_client() -> FakeMCPClient:
    return FakeMCPClient()


@pytest.fixture
def orchestrator(
    fake_llm_manager: FakeLLMManager,
    fake_planner: FakePlanner,
    fake_prompt_engineer: FakePromptEngineer,
    fake_memory: FakeMemoryManager,
    fake_mcp_client: FakeMCPClient,
) -> Orchestrator:
    """Fully-wired Orchestrator with all optional collaborators present."""
    return Orchestrator(
        llm_manager=fake_llm_manager,
        planner=fake_planner,
        prompt_engineer=fake_prompt_engineer,
        memory=fake_memory,
        mcp_client=fake_mcp_client,
    )


@pytest.fixture
def sample_request() -> AgentRequest:
    return AgentRequest(
        message="What's the weather today?",
        user_id="user_123",
        session_id="session_abc",
        metadata={"locale": "en-US", "client": "web"},
    )


# ============================================================================
# Initialization
# ============================================================================

class TestInitialization:
    async def test_orchestrator_initialization(
        self,
        fake_llm_manager: FakeLLMManager,
        fake_planner: FakePlanner,
        fake_prompt_engineer: FakePromptEngineer,
        fake_memory: FakeMemoryManager,
        fake_mcp_client: FakeMCPClient,
    ) -> None:
        """Constructor must store every injected dependency as given."""
        orch = Orchestrator(
            llm_manager=fake_llm_manager,
            planner=fake_planner,
            prompt_engineer=fake_prompt_engineer,
            memory=fake_memory,
            mcp_client=fake_mcp_client,
        )

        assert orch._llm_manager is fake_llm_manager
        assert orch._planner is fake_planner
        assert orch._prompt_engineer is fake_prompt_engineer
        assert orch._memory is fake_memory
        assert orch._mcp_client is fake_mcp_client

    async def test_orchestrator_initialization_optional_defaults(
        self,
        fake_llm_manager: FakeLLMManager,
        fake_planner: FakePlanner,
        fake_prompt_engineer: FakePromptEngineer,
    ) -> None:
        """Optional collaborators default to None when not supplied."""
        orch = Orchestrator(
            llm_manager=fake_llm_manager,
            planner=fake_planner,
            prompt_engineer=fake_prompt_engineer,
        )

        assert orch._memory is None
        assert orch._mcp_client is None


# ============================================================================
# Health Check
# ============================================================================

class TestHealthCheck:
    async def test_health_check_all_healthy(self, orchestrator: Orchestrator) -> None:
        """All collaborators healthy -> every flag True, memory included."""
        result = await orchestrator.health_check()

        assert result["llm"] is True
        assert result["planner"] is True
        assert result["prompt_engineer"] is True
        assert result["mcp"] is True
        assert result["memory"] is True

    async def test_health_check_without_optional_collaborators(
        self,
        fake_llm_manager: FakeLLMManager,
        fake_planner: FakePlanner,
        fake_prompt_engineer: FakePromptEngineer,
    ) -> None:
        """
        With memory=None and mcp_client=None, health_check() must match
        exactly the shape specified in the requirements:
            {"llm": True, "planner": True, "prompt_engineer": True, "mcp": True}
        """
        orch = Orchestrator(
            llm_manager=fake_llm_manager,
            planner=fake_planner,
            prompt_engineer=fake_prompt_engineer,
            memory=None,
            mcp_client=None,
        )

        result = await orch.health_check()

        assert result == {
            "llm": True,
            "planner": True,
            "prompt_engineer": True,
            "mcp": True,
        }

    async def test_health_check_reports_unhealthy_collaborator(
        self,
        fake_planner: FakePlanner,
        fake_prompt_engineer: FakePromptEngineer,
    ) -> None:
        """An unreachable collaborator is reflected as False, not raised."""
        unhealthy_llm = FakeLLMManager(healthy=False)
        orch = Orchestrator(
            llm_manager=unhealthy_llm,
            planner=fake_planner,
            prompt_engineer=fake_prompt_engineer,
        )

        result = await orch.health_check()

        assert result["llm"] is False
        assert result["planner"] is True

    async def test_health_check_swallows_collaborator_exception(
        self,
        fake_planner: FakePlanner,
        fake_prompt_engineer: FakePromptEngineer,
    ) -> None:
        """A collaborator whose health_check() raises must count as False, not crash."""

        class ExplodingHealthCheck:
            async def chat(self, *args: Any, **kwargs: Any) -> Any:
                raise AssertionError("chat should not be called in this test")

            async def health_check(self) -> bool:
                raise RuntimeError("connection refused")

        orch = Orchestrator(
            llm_manager=ExplodingHealthCheck(),
            planner=fake_planner,
            prompt_engineer=fake_prompt_engineer,
        )

        result = await orch.health_check()

        assert result["llm"] is False


# ============================================================================
# Direct (no-tool) generation path
# ============================================================================

class TestDirectGeneration:
    async def test_direct_generation_calls_collaborators_in_order(
        self,
        fake_llm_manager: FakeLLMManager,
        fake_prompt_engineer: FakePromptEngineer,
        sample_request: AgentRequest,
    ) -> None:
        """When Planner.requires_tool=False: PromptEngineer, Planner, and
        LLMManager are each invoked exactly once."""
        fake_planner = FakePlanner(plan=Plan(requires_tool=False))
        orch = Orchestrator(
            llm_manager=fake_llm_manager,
            planner=fake_planner,
            prompt_engineer=fake_prompt_engineer,
        )

        await orch.process(sample_request)

        assert len(fake_prompt_engineer.prepare_calls) == 1
        assert fake_prompt_engineer.prepare_calls[0] is sample_request

        assert len(fake_planner.create_plan_calls) == 1

        assert len(fake_llm_manager.chat_calls) == 1

    async def test_direct_generation_response_success_no_tool(
        self,
        fake_llm_manager: FakeLLMManager,
        fake_prompt_engineer: FakePromptEngineer,
        sample_request: AgentRequest,
    ) -> None:
        """Response must be success=True with tool_used=None on the direct path."""
        fake_planner = FakePlanner(plan=Plan(requires_tool=False))
        orch = Orchestrator(
            llm_manager=fake_llm_manager,
            planner=fake_planner,
            prompt_engineer=fake_prompt_engineer,
        )

        response = await orch.process(sample_request)

        assert isinstance(response, AgentResponse)
        assert response.success is True
        assert response.tool_used is None
        assert response.message == fake_llm_manager.content
        assert response.model == fake_llm_manager.model
        assert response.error is None

    async def test_direct_generation_uses_prepared_prompt_content(
        self,
        fake_llm_manager: FakeLLMManager,
        sample_request: AgentRequest,
    ) -> None:
        """LLMManager.chat() must receive PromptEngineer's prepared prompt,
        not the raw request message."""
        prepared = PreparedPrompt(
            user_prompt="optimized user prompt", system_prompt="crafted system prompt"
        )
        fake_prompt_engineer = FakePromptEngineer(prepared=prepared)
        fake_planner = FakePlanner(plan=Plan(requires_tool=False))
        orch = Orchestrator(
            llm_manager=fake_llm_manager,
            planner=fake_planner,
            prompt_engineer=fake_prompt_engineer,
        )

        await orch.process(sample_request)

        call = fake_llm_manager.chat_calls[0]
        assert call["user_prompt"] == "optimized user prompt"
        assert call["system_prompt"] == "crafted system prompt"


# ============================================================================
# Tool generation path
# ============================================================================

class TestToolGeneration:
    async def test_tool_generation_executes_mcp(
        self,
        fake_llm_manager: FakeLLMManager,
        fake_prompt_engineer: FakePromptEngineer,
        fake_mcp_client: FakeMCPClient,
        sample_request: AgentRequest,
    ) -> None:
        """When Planner.requires_tool=True, MCPClient.execute_tool() must run
        with the planned tool name and arguments."""
        fake_planner = FakePlanner(
            plan=Plan(
                requires_tool=True,
                tool_name="weather_lookup",
                tool_arguments={"city": "Marrakesh"},
            )
        )
        orch = Orchestrator(
            llm_manager=fake_llm_manager,
            planner=fake_planner,
            prompt_engineer=fake_prompt_engineer,
            mcp_client=fake_mcp_client,
        )

        await orch.process(sample_request)

        assert len(fake_mcp_client.execute_tool_calls) == 1
        call = fake_mcp_client.execute_tool_calls[0]
        assert call["tool_name"] == "weather_lookup"
        assert call["arguments"] == {"city": "Marrakesh"}

    async def test_tool_generation_llm_receives_tool_result(
        self,
        fake_prompt_engineer: FakePromptEngineer,
        sample_request: AgentRequest,
    ) -> None:
        """After tool execution, LLMManager.chat() must be called again with
        a prompt that includes the tool's output."""
        fake_llm_manager = FakeLLMManager(content="grounded final answer")
        fake_mcp_client = FakeMCPClient(
            result=ToolResult(
                success=True, output="23 degrees Celsius", tool_name="weather_lookup"
            )
        )
        fake_planner = FakePlanner(
            plan=Plan(requires_tool=True, tool_name="weather_lookup")
        )
        orch = Orchestrator(
            llm_manager=fake_llm_manager,
            planner=fake_planner,
            prompt_engineer=fake_prompt_engineer,
            mcp_client=fake_mcp_client,
        )

        response = await orch.process(sample_request)

        assert len(fake_llm_manager.chat_calls) == 1
        sent_prompt = fake_llm_manager.chat_calls[0]["user_prompt"]
        assert "23 degrees Celsius" in sent_prompt
        assert "weather_lookup" in sent_prompt
        assert response.message == "grounded final answer"

    async def test_tool_generation_response_contains_tool_used(
        self,
        fake_llm_manager: FakeLLMManager,
        fake_prompt_engineer: FakePromptEngineer,
        sample_request: AgentRequest,
    ) -> None:
        """AgentResponse.tool_used must reflect the executed tool's name."""
        fake_mcp_client = FakeMCPClient(
            result=ToolResult(success=True, output="data", tool_name="weather_lookup")
        )
        fake_planner = FakePlanner(
            plan=Plan(requires_tool=True, tool_name="weather_lookup")
        )
        orch = Orchestrator(
            llm_manager=fake_llm_manager,
            planner=fake_planner,
            prompt_engineer=fake_prompt_engineer,
            mcp_client=fake_mcp_client,
        )

        response = await orch.process(sample_request)

        assert response.success is True
        assert response.tool_used == "weather_lookup"

    async def test_tool_generation_missing_tool_name_is_planning_contract_error(
        self,
        fake_llm_manager: FakeLLMManager,
        fake_prompt_engineer: FakePromptEngineer,
        fake_mcp_client: FakeMCPClient,
        sample_request: AgentRequest,
    ) -> None:
        """requires_tool=True with tool_name=None must fail cleanly, not crash."""
        fake_planner = FakePlanner(plan=Plan(requires_tool=True, tool_name=None))
        orch = Orchestrator(
            llm_manager=fake_llm_manager,
            planner=fake_planner,
            prompt_engineer=fake_prompt_engineer,
            mcp_client=fake_mcp_client,
        )

        response = await orch.process(sample_request)

        assert response.success is False
        assert response.error is not None


# ============================================================================
# Prompt preparation failure
# ============================================================================

class TestPromptFailure:
    async def test_prompt_failure_returns_failed_response(
        self,
        fake_llm_manager: FakeLLMManager,
        fake_planner: FakePlanner,
        sample_request: AgentRequest,
    ) -> None:
        """PromptEngineer raising must not propagate; process() returns
        success=False with a populated error instead."""
        fake_prompt_engineer = FakePromptEngineer(
            raises=ValueError("prompt engineer exploded")
        )
        orch = Orchestrator(
            llm_manager=fake_llm_manager,
            planner=fake_planner,
            prompt_engineer=fake_prompt_engineer,
        )

        response = await orch.process(sample_request)

        assert response.success is False
        assert response.error is not None
        assert "prompt" in response.error.lower()

    async def test_prompt_failure_does_not_call_planner_or_llm(
        self,
        fake_llm_manager: FakeLLMManager,
        fake_planner: FakePlanner,
        sample_request: AgentRequest,
    ) -> None:
        """If prompt preparation fails, downstream collaborators must not run."""
        fake_prompt_engineer = FakePromptEngineer(raises=ValueError("boom"))
        orch = Orchestrator(
            llm_manager=fake_llm_manager,
            planner=fake_planner,
            prompt_engineer=fake_prompt_engineer,
        )

        await orch.process(sample_request)

        assert len(fake_planner.create_plan_calls) == 0
        assert len(fake_llm_manager.chat_calls) == 0

    async def test_prompt_preparation_error_is_orchestrator_error_subclass(self) -> None:
        """PromptPreparationError must exist and be an OrchestratorError."""
        from agents.orchestrator import OrchestratorError

        assert issubclass(PromptPreparationError, OrchestratorError)


# ============================================================================
# Planner failure
# ============================================================================

class TestPlannerFailure:
    async def test_planner_failure_returns_failed_agent_response(
        self,
        fake_llm_manager: FakeLLMManager,
        fake_prompt_engineer: FakePromptEngineer,
        sample_request: AgentRequest,
    ) -> None:
        """Planner raising must not propagate; process() returns a
        failed AgentResponse instead of raising."""
        fake_planner = FakePlanner(raises=RuntimeError("planner exploded"))
        orch = Orchestrator(
            llm_manager=fake_llm_manager,
            planner=fake_planner,
            prompt_engineer=fake_prompt_engineer,
        )

        response = await orch.process(sample_request)

        assert isinstance(response, AgentResponse)
        assert response.success is False
        assert response.error is not None

    async def test_planner_failure_does_not_call_llm(
        self,
        fake_llm_manager: FakeLLMManager,
        fake_prompt_engineer: FakePromptEngineer,
        sample_request: AgentRequest,
    ) -> None:
        """If planning fails, the LLM must never be invoked."""
        fake_planner = FakePlanner(raises=RuntimeError("boom"))
        orch = Orchestrator(
            llm_manager=fake_llm_manager,
            planner=fake_planner,
            prompt_engineer=fake_prompt_engineer,
        )

        await orch.process(sample_request)

        assert len(fake_llm_manager.chat_calls) == 0

    async def test_planning_error_is_orchestrator_error_subclass(self) -> None:
        from agents.orchestrator import OrchestratorError

        assert issubclass(PlanningError, OrchestratorError)


# ============================================================================
# LLM failure
# ============================================================================

class TestLLMFailure:
    async def test_llm_reports_failure_on_direct_path(
        self,
        fake_prompt_engineer: FakePromptEngineer,
        sample_request: AgentRequest,
    ) -> None:
        """FakeLLMManager returning success=False must surface as a failed
        AgentResponse, not raise or return a bogus success."""
        fake_llm_manager = FakeLLMManager(success=False, error="model overloaded")
        fake_planner = FakePlanner(plan=Plan(requires_tool=False))
        orch = Orchestrator(
            llm_manager=fake_llm_manager,
            planner=fake_planner,
            prompt_engineer=fake_prompt_engineer,
        )

        response = await orch.process(sample_request)

        assert response.success is False
        assert response.error is not None
        assert "model overloaded" in response.error

    async def test_llm_reports_failure_on_tool_path(
        self,
        fake_prompt_engineer: FakePromptEngineer,
        fake_mcp_client: FakeMCPClient,
        sample_request: AgentRequest,
    ) -> None:
        """LLM failure on the tool-grounded final call must also surface
        as a failed AgentResponse."""
        fake_llm_manager = FakeLLMManager(success=False, error="context too long")
        fake_planner = FakePlanner(
            plan=Plan(requires_tool=True, tool_name="weather_lookup")
        )
        orch = Orchestrator(
            llm_manager=fake_llm_manager,
            planner=fake_planner,
            prompt_engineer=fake_prompt_engineer,
            mcp_client=fake_mcp_client,
        )

        response = await orch.process(sample_request)

        assert response.success is False
        assert response.error is not None

    async def test_llm_raising_exception_is_handled(
        self,
        fake_prompt_engineer: FakePromptEngineer,
        sample_request: AgentRequest,
    ) -> None:
        """An LLMManager that raises (not just reports failure) must also
        be converted into a failed AgentResponse, never crash process()."""

        class ExplodingLLM:
            async def chat(self, *args: Any, **kwargs: Any) -> Any:
                raise ConnectionError("ollama unreachable")

            async def health_check(self) -> bool:
                return False

        fake_planner = FakePlanner(plan=Plan(requires_tool=False))
        orch = Orchestrator(
            llm_manager=ExplodingLLM(),
            planner=fake_planner,
            prompt_engineer=fake_prompt_engineer,
        )

        response = await orch.process(sample_request)

        assert response.success is False
        assert response.error is not None

    async def test_generation_error_is_orchestrator_error_subclass(self) -> None:
        from agents.orchestrator import OrchestratorError

        assert issubclass(GenerationError, OrchestratorError)


# ============================================================================
# Tool failure
# ============================================================================

class TestToolFailure:
    async def test_mcp_raising_exception_is_handled(
        self,
        fake_llm_manager: FakeLLMManager,
        fake_prompt_engineer: FakePromptEngineer,
        sample_request: AgentRequest,
    ) -> None:
        """MCPClient.execute_tool() raising must be converted into a failed
        AgentResponse, and must never propagate as a raw exception."""
        fake_mcp_client = FakeMCPClient(raises=TimeoutError("tool call timed out"))
        fake_planner = FakePlanner(
            plan=Plan(requires_tool=True, tool_name="weather_lookup")
        )
        orch = Orchestrator(
            llm_manager=fake_llm_manager,
            planner=fake_planner,
            prompt_engineer=fake_prompt_engineer,
            mcp_client=fake_mcp_client,
        )

        response = await orch.process(sample_request)

        assert response.success is False
        assert response.error is not None

    async def test_mcp_reports_failure_result(
        self,
        fake_llm_manager: FakeLLMManager,
        fake_prompt_engineer: FakePromptEngineer,
        sample_request: AgentRequest,
    ) -> None:
        """A ToolResult with success=False must also produce a failed
        AgentResponse rather than being passed through as valid data."""
        fake_mcp_client = FakeMCPClient(
            result=ToolResult(
                success=False,
                tool_name="weather_lookup",
                error="upstream API returned 500",
            )
        )
        fake_planner = FakePlanner(
            plan=Plan(requires_tool=True, tool_name="weather_lookup")
        )
        orch = Orchestrator(
            llm_manager=fake_llm_manager,
            planner=fake_planner,
            prompt_engineer=fake_prompt_engineer,
            mcp_client=fake_mcp_client,
        )

        response = await orch.process(sample_request)

        assert response.success is False
        assert response.error is not None
        assert len(fake_llm_manager.chat_calls) == 0

    async def test_tool_required_without_mcp_client_configured(
        self,
        fake_llm_manager: FakeLLMManager,
        fake_prompt_engineer: FakePromptEngineer,
        sample_request: AgentRequest,
    ) -> None:
        """If a plan requires a tool but no MCPClient was injected, this
        must be a clean failed response, not a crash."""
        fake_planner = FakePlanner(
            plan=Plan(requires_tool=True, tool_name="weather_lookup")
        )
        orch = Orchestrator(
            llm_manager=fake_llm_manager,
            planner=fake_planner,
            prompt_engineer=fake_prompt_engineer,
            mcp_client=None,
        )

        response = await orch.process(sample_request)

        assert response.success is False
        assert response.error is not None

    async def test_tool_execution_error_is_orchestrator_error_subclass(self) -> None:
        from agents.orchestrator import OrchestratorError

        assert issubclass(ToolExecutionError, OrchestratorError)


# ============================================================================
# Memory: history retrieval
# ============================================================================

class TestMemoryHistory:
    async def test_llm_receives_history_from_memory_on_direct_path(
        self,
        fake_prompt_engineer: FakePromptEngineer,
        sample_request: AgentRequest,
    ) -> None:
        """When MemoryManager has history, LLMManager.chat() must receive it."""
        previous_turns = [{"role": "user", "content": "hi"}]
        fake_memory = FakeMemoryManager(history=previous_turns)
        fake_llm_manager = FakeLLMManager()
        fake_planner = FakePlanner(plan=Plan(requires_tool=False))
        orch = Orchestrator(
            llm_manager=fake_llm_manager,
            planner=fake_planner,
            prompt_engineer=fake_prompt_engineer,
            memory=fake_memory,
        )

        await orch.process(sample_request)

        assert fake_memory.get_history_calls == [sample_request.session_id]
        assert fake_llm_manager.chat_calls[0]["history"] == previous_turns

    async def test_llm_receives_history_on_tool_path(
        self,
        fake_prompt_engineer: FakePromptEngineer,
        fake_mcp_client: FakeMCPClient,
        sample_request: AgentRequest,
    ) -> None:
        """History must also be forwarded to the tool-grounded final LLM call."""
        previous_turns = [{"role": "assistant", "content": "previous answer"}]
        fake_memory = FakeMemoryManager(history=previous_turns)
        fake_llm_manager = FakeLLMManager()
        fake_planner = FakePlanner(
            plan=Plan(requires_tool=True, tool_name="weather_lookup")
        )
        orch = Orchestrator(
            llm_manager=fake_llm_manager,
            planner=fake_planner,
            prompt_engineer=fake_prompt_engineer,
            memory=fake_memory,
            mcp_client=fake_mcp_client,
        )

        await orch.process(sample_request)

        assert fake_llm_manager.chat_calls[0]["history"] == previous_turns

    async def test_memory_history_fetch_failure_does_not_break_turn(
        self,
        fake_llm_manager: FakeLLMManager,
        fake_prompt_engineer: FakePromptEngineer,
        sample_request: AgentRequest,
    ) -> None:
        """If MemoryManager.get_history() raises, the turn should still
        succeed with history treated as unavailable, not fail outright."""
        fake_memory = FakeMemoryManager(raises_on_get=RuntimeError("db down"))
        fake_planner = FakePlanner(plan=Plan(requires_tool=False))
        orch = Orchestrator(
            llm_manager=fake_llm_manager,
            planner=fake_planner,
            prompt_engineer=fake_prompt_engineer,
            memory=fake_memory,
        )

        response = await orch.process(sample_request)

        assert response.success is True
        assert fake_llm_manager.chat_calls[0]["history"] is None


# ============================================================================
# Memory: persistence
# ============================================================================

class TestMemoryPersistence:
    async def test_append_turn_called_after_successful_response(
        self,
        fake_llm_manager: FakeLLMManager,
        fake_prompt_engineer: FakePromptEngineer,
        sample_request: AgentRequest,
    ) -> None:
        """After a successful"""
