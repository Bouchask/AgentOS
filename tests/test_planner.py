"""Deterministic unit tests for the dependency-free Planner."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import pytest

from agents.planner import (
    Complexity,
    ComplexityEstimationError,
    ExecutionPlan,
    ExecutionStrategy,
    IntentDetectionError,
    PlanType,
    Planner,
    PlannerConfig,
    PlanningError,
    ToolCall,
    ToolSelectionError,
)
from agents.prompt_engineer import PreparedPrompt, PromptEngineer, PromptType


@pytest.fixture
def planner() -> Planner:
    """Return a planner using only its default pure strategies."""
    return Planner()


def prepared(text: str, prompt_type: PromptType = PromptType.GENERAL, tokens: int = 20) -> PreparedPrompt:
    """Create minimal PromptEngineer output for focused planner tests."""
    return PreparedPrompt(
        original_prompt=text,
        optimized_prompt=text,
        system_prompt="system",
        prompt_type=prompt_type,
        estimated_tokens=tokens,
    )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("prompt", "prompt_type", "expected_model"),
    [
        ("Write a Python function", PromptType.CODING, "deepseek-r1:8b"),
        ("Write a short story", PromptType.CREATIVE, "oroboroslabs/claude-fable-5Q"),
        ("Explain HTTP status codes", PromptType.GENERAL, "chevalblanc/gpt-4o-mini:latest"),
    ],
)
async def test_direct_plan_selects_model_without_tool(
    planner: Planner,
    prompt: str,
    prompt_type: PromptType,
    expected_model: str,
) -> None:
    """Direct requests select the configured model and avoid external tools."""
    plan = await planner.plan(prepared(prompt, prompt_type))

    assert isinstance(plan, ExecutionPlan)
    assert plan.requires_tool is False
    assert plan.plan_type is PlanType.DIRECT_RESPONSE
    assert plan.strategy is ExecutionStrategy.DIRECT
    assert plan.preferred_model == expected_model
    assert plan.tool_call is None
    assert plan.estimated_steps == 1


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("prompt", "expected_tool"),
    [
        ("Search latest AI news online", "search"),
        ("Query the database for customer records", "mongodb"),
        ("Send an email to the engineering team", "gmail"),
        ("Read the files in the project directory", "filesystem"),
        ("Read file reports/mcp.pdf", "pdf"),
    ],
)
async def test_tool_dependent_requests_create_tool_plan(
    planner: Planner,
    prompt: str,
    expected_tool: str,
) -> None:
    """Explicit external-data/action requests return, but never execute, a call."""
    plan = await planner.plan(prepared(prompt, PromptType.GENERAL))

    assert plan.requires_tool is True
    assert plan.strategy is ExecutionStrategy.SINGLE_TOOL
    assert plan.tool_call is not None
    assert plan.tool_name == expected_tool
    if expected_tool == "pdf":
        assert plan.tool_arguments["path"] == "reports/mcp.pdf"
    elif expected_tool == "gmail":
        assert plan.tool_arguments["operation"] == "send"
    else:
        assert plan.tool_arguments["query"] == prompt
    assert 0.0 <= plan.confidence <= 1.0


@pytest.mark.asyncio
async def test_simple_math_remains_direct(planner: Planner) -> None:
    """Simple arithmetic does not force a calculator tool call."""
    plan = await planner.plan(prepared("What is 2 + 2?"))

    assert plan.requires_tool is False
    assert plan.tool_call is None
    assert plan.strategy is ExecutionStrategy.DIRECT


@pytest.mark.asyncio
async def test_resume_send_extracts_the_gmail_delivery_fields(planner: Planner) -> None:
    """Natural-language email requests become a complete, executable Gmail call."""
    plan = await planner.plan(prepared("Send this resume to mr.bouchakyahya@gmail.com with subject: My resume for internship"))

    assert plan.tool_name == "gmail"
    assert plan.tool_arguments["operation"] == "send"
    assert plan.tool_arguments["to"] == "mr.bouchakyahya@gmail.com"
    assert plan.tool_arguments["subject"] == "My resume for internship"
    assert plan.tool_arguments["body"]
    assert plan.tool_arguments["require_attachment"] is True


@pytest.mark.asyncio
async def test_analysis_uses_reasoning_strategy(planner: Planner) -> None:
    """Analysis can remain local while receiving the reasoning strategy hint."""
    plan = await planner.plan(prepared("Analyze the trade-offs", PromptType.ANALYSIS))

    assert plan.requires_tool is False
    assert plan.strategy is ExecutionStrategy.CHAIN_OF_THOUGHT
    assert plan.complexity is Complexity.MEDIUM
    assert plan.preferred_model == "Tesleum/Claude-Agent:latest"


def test_intent_detection_uses_prompt_type_and_capability_signals(planner: Planner) -> None:
    """Planner intent augments PromptEngineer type with operational intent."""
    intent, confidence = planner.determine_intent(
        prepared("Check my calendar for tomorrow", PromptType.GENERAL)
    )

    assert intent == "calendar"
    assert confidence == pytest.approx(0.95)


@pytest.mark.parametrize(
    ("prompt", "intent", "expected"),
    [
        (prepared("Hello"), "general", Complexity.LOW),
        (prepared("Implement API", PromptType.CODING), "coding", Complexity.MEDIUM),
        (
            prepared("First research, then compare, and finally summarize results"),
            "research",
            Complexity.HIGH,
        ),
    ],
)
def test_complexity_uses_multiple_task_signals(
    planner: Planner,
    prompt: PreparedPrompt,
    intent: str,
    expected: Complexity,
) -> None:
    """Complexity reflects intent and task shape rather than character count alone."""
    assert planner.estimate_complexity(prompt, intent) is expected


@pytest.mark.asyncio
async def test_create_plan_adapts_orchestrator_contract(planner: Planner) -> None:
    """The adapter exposes all attributes read by the existing Orchestrator."""
    plan = await planner.create_plan(
        prompt=prepared("Search latest release notes", PromptType.RESEARCH),
        request=object(),
    )

    assert plan.requires_tool is True
    assert plan.tool_name == "search"
    assert plan.tool_arguments
    assert plan.reasoning == plan.reason
    assert plan.planning_metadata is plan.metadata


def test_execution_plan_compatibility_properties_are_safe_copies() -> None:
    """Tool arguments cannot be mutated through the compatibility property."""
    plan = ExecutionPlan(
        requires_tool=True,
        plan_type=PlanType.TOOL_EXECUTION,
        strategy=ExecutionStrategy.SINGLE_TOOL,
        complexity=Complexity.LOW,
        preferred_model="model",
        tool_call=ToolCall("search", {"query": "news"}, confidence=0.9),
        confidence=0.9,
        reason="Current data requested.",
    )

    arguments = plan.tool_arguments
    arguments["query"] = "changed"

    assert plan.tool_arguments == {"query": "news"}
    assert plan.tool_name == "search"


def test_validate_plan_rejects_inconsistent_states(planner: Planner) -> None:
    """Impossible tool and confidence combinations are rejected before execution."""
    missing_tool = ExecutionPlan(
        requires_tool=True,
        plan_type=PlanType.TOOL_EXECUTION,
        strategy=ExecutionStrategy.SINGLE_TOOL,
        complexity=Complexity.LOW,
        preferred_model="model",
        tool_call=None,
        confidence=0.8,
        reason="invalid",
    )
    bad_confidence = ExecutionPlan(
        requires_tool=False,
        plan_type=PlanType.DIRECT_RESPONSE,
        strategy=ExecutionStrategy.DIRECT,
        complexity=Complexity.LOW,
        preferred_model="model",
        tool_call=None,
        confidence=1.1,
        reason="invalid",
    )

    with pytest.raises(PlanningError, match="requires_tool"):
        planner.validate_plan(missing_tool)
    with pytest.raises(PlanningError, match="confidence"):
        planner.validate_plan(bad_confidence)


class InvalidIntentClassifier:
    """Classifier double returning a malformed intent mapping."""

    def classify(self, prompt: PreparedPrompt) -> dict[str, str]:
        return {"coding": "high"}


class InvalidComplexityEstimator:
    """Estimator double returning an invalid negative complexity score."""

    def score(self, prompt: PreparedPrompt, intent: str) -> float:
        return -1.0


@dataclass
class StaticSelector:
    """Selector double returning a supplied proposal without external effects."""

    proposal: ToolCall | None

    def select(self, prompt: PreparedPrompt, intent: str) -> ToolCall | None:
        return self.proposal


def test_invalid_injected_strategies_raise_domain_errors() -> None:
    """Extension failures are translated into planner-specific public errors."""
    prompt = prepared("Task")

    with pytest.raises(IntentDetectionError):
        Planner(intent_classifiers=[InvalidIntentClassifier()]).determine_intent(prompt)  # type: ignore[list-item]
    with pytest.raises(ComplexityEstimationError):
        Planner(complexity_estimators=[InvalidComplexityEstimator()]).estimate_complexity(prompt, "general")  # type: ignore[list-item]
    with pytest.raises(ToolSelectionError):
        Planner(tool_selectors=[StaticSelector(ToolCall("", confidence=0.5))]).select_tool(prompt, "general")


def test_highest_confidence_injected_tool_is_selected() -> None:
    """Multiple capability providers are resolved deterministically by confidence."""
    planner = Planner(
        tool_selectors=[
            StaticSelector(ToolCall("low", confidence=0.4)),
            StaticSelector(ToolCall("high", confidence=0.9)),
        ]
    )

    selected = planner.select_tool(prepared("Task"), "general")

    assert selected is not None
    assert selected.tool_name == "high"


def test_configuration_controls_model_and_tool_identifiers() -> None:
    """Model and capability names are supplied entirely by injected configuration."""
    config = PlannerConfig(
        models={
            "general": "general-model",
            "coding": "code-model",
            "creative": "creative-model",
            "reasoning": "reasoning-model",
        },
        tools={"search": "web-search"},
    )
    planner = Planner(configuration=config)

    assert planner.choose_model(prepared("Code", PromptType.CODING), "coding", Complexity.MEDIUM) == "code-model"
    selected = planner.select_tool(prepared("latest news"), "research")
    assert selected is not None
    assert selected.tool_name == "web-search"


def test_invalid_configuration_and_prompt_are_rejected() -> None:
    """Construction and planning failures use the Planner error hierarchy."""
    with pytest.raises(PlanningError, match="Invalid planner configuration"):
        Planner(configuration={"models": {"general": "only-one"}})

    with pytest.raises(PlanningError, match="non-empty PreparedPrompt"):
        Planner()._validate_prompt(prepared("   "))


@pytest.mark.asyncio
async def test_planner_integrates_with_prompt_engineer_output() -> None:
    """Real PromptEngineer output is accepted without adapters or services."""
    prepared_prompt = await PromptEngineer().prepare("Write a Python class for a queue")
    plan = await Planner().plan(prepared_prompt)

    assert plan.requires_tool is False
    assert plan.preferred_model == "deepseek-r1:8b"
    assert plan.metadata["source_prompt_type"] == "coding"


@pytest.mark.asyncio
async def test_health_check_is_local(planner: Planner) -> None:
    """Planner health has no dependency on tools, models, or networks."""
    assert await planner.health_check() == {"status": "healthy"}
