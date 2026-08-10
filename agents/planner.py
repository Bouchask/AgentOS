"""Structured, provider-independent execution planning for the AI Operating System.

The planner decides how a prepared request should be fulfilled.  It does not
contact models, tools, databases, networks, or application frameworks; those
operations are owned by collaborators injected into the Orchestrator.
"""

from __future__ import annotations

import logging
import re
import time
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Protocol, runtime_checkable

from pydantic import BaseModel, Field, field_validator

from agents.prompt_engineer import PreparedPrompt, PromptType


class PlanType(str, Enum):
    """The broad execution shape selected for a request."""

    DIRECT_RESPONSE = "direct_response"
    TOOL_EXECUTION = "tool_execution"
    MULTI_STEP = "multi_step"
    RESEARCH = "research"
    WORKFLOW = "workflow"


class Complexity(str, Enum):
    """Relative planning complexity, independent of model token limits."""

    LOW = "low"
    MEDIUM = "medium"
    HIGH = "high"


class ExecutionStrategy(str, Enum):
    """A non-executing strategy hint for the orchestration layer."""

    DIRECT = "direct"
    SINGLE_TOOL = "single_tool"
    MULTI_TOOL = "multi_tool"
    CHAIN_OF_THOUGHT = "chain_of_thought"
    REASONING = "reasoning"


class PlanningError(Exception):
    """Base error for invalid or failed planning operations."""


class ToolSelectionError(PlanningError):
    """Raised when a tool-dependent request cannot be mapped to a tool."""


class ComplexityEstimationError(PlanningError):
    """Raised when an injected complexity estimator returns invalid output."""


class IntentDetectionError(PlanningError):
    """Raised when an injected intent classifier returns invalid output."""


@dataclass(slots=True)
class ToolCall:
    """A proposed tool invocation; the Planner never executes it.

    Attributes:
        tool_name: Logical tool capability name.
        arguments: JSON-compatible arguments for the future tool adapter.
        reason: Brief user-facing-safe explanation for selecting the tool.
        confidence: Planner confidence in the tool selection, from zero to one.
        required: Whether a direct LLM response would risk stale or unavailable data.
    """

    tool_name: str
    arguments: dict[str, Any] = field(default_factory=dict)
    reason: str = ""
    confidence: float = 0.0
    required: bool = True


@dataclass(slots=True)
class ExecutionPlan:
    """The complete decision returned by ``Planner.plan``.

    The compatibility properties allow this object to satisfy the existing
    Orchestrator ``Plan`` protocol without importing Orchestrator and creating
    a dependency cycle.
    """

    requires_tool: bool
    plan_type: PlanType
    strategy: ExecutionStrategy
    complexity: Complexity
    preferred_model: str
    tool_call: ToolCall | None
    confidence: float
    reason: str
    metadata: dict[str, Any] = field(default_factory=dict)
    estimated_steps: int = 1

    @property
    def tool_name(self) -> str | None:
        """Return the Orchestrator-compatible selected tool name."""
        return self.tool_call.tool_name if self.tool_call else None

    @property
    def tool_arguments(self) -> dict[str, Any]:
        """Return the Orchestrator-compatible selected tool arguments."""
        return dict(self.tool_call.arguments) if self.tool_call else {}

    @property
    def reasoning(self) -> str:
        """Return the Orchestrator-compatible planning explanation."""
        return self.reason

    @property
    def planning_metadata(self) -> dict[str, Any]:
        """Return the Orchestrator-compatible diagnostic metadata."""
        return self.metadata


class PlannerConfig(BaseModel):
    """Validated policy configuration for a Planner instance.

    All model and tool identifiers are data, not planner control flow.  A
    composition root may replace these defaults for a different local model
    registry or MCP capability catalogue without modifying planner code.
    """

    models: dict[str, str] = Field(
        default_factory=lambda: {
            "general": "chevalblanc/gpt-4o-mini:latest",
            "coding": "deepseek-r1:8b",
            "creative": "oroboroslabs/claude-fable-5Q",
            "reasoning": "Tesleum/Claude-Agent:latest",
        }
    )
    tools: dict[str, str] = Field(
        default_factory=lambda: {
            "search": "search",
            "database": "mongodb",
            "email": "gmail",
            "filesystem": "filesystem",
            "pdf": "pdf",
        }
    )
    high_complexity_score: float = Field(default=5.0, gt=0)
    medium_complexity_score: float = Field(default=2.0, gt=0)
    max_query_characters: int = Field(default=4_000, ge=100, le=50_000)

    @field_validator("models")
    @classmethod
    def required_model_keys(cls, models: dict[str, str]) -> dict[str, str]:
        """Require logical model roles while leaving names deployment-specific."""
        missing = {"general", "coding", "creative", "reasoning"} - set(models)
        if missing or any(not value.strip() for value in models.values()):
            raise ValueError(f"models must contain non-empty values for: {sorted(missing)}")
        return models


@runtime_checkable
class IntentClassifier(Protocol):
    """Pluggable classifier contract used to identify planning intent."""

    def classify(self, prompt: PreparedPrompt) -> Mapping[str, float]:
        """Return normalized-or-not intent confidence contributions."""


@runtime_checkable
class ComplexityEstimator(Protocol):
    """Pluggable estimator contract for independent complexity signals."""

    def score(self, prompt: PreparedPrompt, intent: str) -> float:
        """Return a non-negative complexity contribution."""


@runtime_checkable
class ToolSelector(Protocol):
    """Pluggable tool-routing contract; implementations must not execute tools."""

    def select(self, prompt: PreparedPrompt, intent: str) -> ToolCall | None:
        """Return a proposed call, or ``None`` when no tool applies."""


class PreparedPromptIntentClassifier:
    """Uses PromptEngineer intent plus narrow planner-specific capability cues."""

    _aliases = {
        PromptType.CODING: "coding",
        PromptType.RESEARCH: "research",
        PromptType.ANALYSIS: "analysis",
        PromptType.TRANSLATION: "translation",
        PromptType.SUMMARIZATION: "summarization",
        PromptType.CREATIVE: "creative",
        PromptType.TOOL_CALL: "tool",
        PromptType.CHAT: "chat",
        PromptType.GENERAL: "general",
    }
    _capability_patterns = {
        "weather": r"\b(current weather|weather forecast|temperature (?:in|for)|forecast)\b",
        "database": r"\b(query (?:the )?(?:database|mongodb)|find (?:records|documents)|database records?)\b",
        "calendar": r"\b(check|add to|create|update) (?:my )?(?:calendar|schedule)|\bschedule (?:a )?(?:meeting|appointment)\b",
        "email": r"\b(send|read|check|search) (?:an )?(?:email|mail)\b|\b(?:gmail|inbox)\b|\bsend\b.{0,100}\bto\s+[^\s@]+@[^\s@]+",
        "filesystem": r"\b(list|read|open|find) (?:the )?(?:files?|folders?|directories)\b",
        "github": r"\b(github|pull request|repository|issue)\b",
        "math": r"\b(calculate|compute|solve)\b|[0-9]+\s*[+*/^-]\s*[0-9]+",
        "workflow": r"\b(workflow|plan|coordinate|schedule.*and|then.*then)\b",
    }

    def classify(self, prompt: PreparedPrompt) -> Mapping[str, float]:
        """Return intent scores from typed prompt output and task cues."""
        scores: dict[str, float] = {self._aliases.get(prompt.prompt_type, "general"): 0.8}
        text = prompt.optimized_prompt
        for intent, pattern in self._capability_patterns.items():
            if re.search(pattern, text, re.IGNORECASE):
                scores[intent] = max(scores.get(intent, 0.0), 0.95)
        if re.search(r"\b(latest|current|today|recent)\b", text, re.IGNORECASE):
            scores["research"] = max(scores.get("research", 0.0), 0.9)
        return scores


class HeuristicComplexityEstimator:
    """Estimates complexity from independent task-shape, not length alone."""

    def score(self, prompt: PreparedPrompt, intent: str) -> float:
        """Return a deterministic score based on task signals.

        Coding, analysis, research, workflows, multi-part instructions, and
        lengthy context each add evidence.  This keeps simple long questions
        from automatically being treated as high-complexity workflows.
        """
        text = prompt.optimized_prompt
        score = 0.0
        if intent in {"coding", "analysis", "translation", "summarization"}:
            score += 2.0
        if intent in {"research", "workflow", "database", "calendar", "email"}:
            score += 3.5
        if len(re.findall(r"\b(?:first|then|after|also|and|finally)\b", text, re.I)) >= 3:
            score += 2.5
        if len(re.findall(r"(?:\n\s*[-*]|\d+\.)", text)) >= 3:
            score += 1.5
        if len(text) > 1_500:
            score += 1.0
        if prompt.estimated_tokens > 1_000:
            score += 1.0
        return score


class CapabilityToolSelector:
    """Maps explicit, current-data requests to configured logical capabilities."""

    _patterns: tuple[tuple[str, str], ...] = (
        ("weather", r"\b(current weather|weather forecast|temperature (?:in|for)|forecast)\b"),
        ("database", r"\b(query (?:the )?(?:database|mongodb)|find (?:records|documents)|database records?)\b"),
        ("calendar", r"\b(check|add to|create|update) (?:my )?(?:calendar|schedule)|\bschedule (?:a )?(?:meeting|appointment)\b"),
        ("email", r"\b(send|read|check|search) (?:an )?(?:email|mail)\b|\b(?:gmail|inbox)\b|\bsend\b.{0,100}\bto\s+[^\s@]+@[^\s@]+"),
        ("pdf", r"\b(?:read|extract|open|summarize|analyze)\s+(?:(?:the|a)\s+)?(?:text from\s+|contents of\s+)?(?:pdf\b|file\s+[^\s]+\.pdf\b)|\bpdf file\b"),
        ("filesystem", r"\b(list|read|open|find) (?:the )?(?:files?|folders?|directories)\b"),
        ("github", r"\b(github|pull request|repository|issue)\b"),
        ("calculator", r"\b(calculate|compute)\b|\d+\s*[+*/^-]\s*\d+"),
        ("vector_search", r"\b(search (?:our|the) documents|knowledge base|semantic search)\b"),
        ("latex", r"\b(?:generate|create|write|make).*(?:pdf|latex)\b"),
    )

    def __init__(self, tools: Mapping[str, str], max_query_characters: int) -> None:
        """Initialize routing with configured logical capability names."""
        self._tools = dict(tools)
        self._max_query_characters = max_query_characters

    def select(self, prompt: PreparedPrompt, intent: str) -> ToolCall | None:
        """Return a tool proposal for explicit capability or freshness requests."""
        text = prompt.optimized_prompt
        for capability, pattern in self._patterns:
            if re.search(pattern, text, re.IGNORECASE) and capability in self._tools:
                return ToolCall(
                    tool_name=self._tools[capability],
                    arguments=self._arguments(capability, text),
                    reason=f"The request explicitly requires the {capability} capability.",
                    confidence=0.95,
                    # Arithmetic is deterministic and normally answerable by
                    # the selected model.  Keep the capability proposal for a
                    # future high-precision calculator policy, but do not
                    # force the Orchestrator down the tool branch today.
                    required=capability != "calculator",
                )
        if (
            intent == "research" or re.search(r"\b(latest|current|today|recent)\b", text, re.I)
        ) and "search" in self._tools:
            return ToolCall(
                tool_name=self._tools["search"],
                arguments={"query": self._query(text)},
                reason="The request depends on current or externally verifiable information.",
                confidence=0.90,
            )
        return None

    def _query(self, text: str) -> str:
        """Produce bounded input suitable for a future tool adapter."""
        return text[: self._max_query_characters].strip()

    def _arguments(self, capability: str, text: str) -> dict[str, Any]:
        """Build capability-specific JSON arguments without executing tools."""
        if capability == "pdf":
            match = re.search(r"(?:file|pdf|document)\s+(?:at|named|called)?\s*[`'\"]?([^\s`'\"]+\.pdf)\b", text, re.IGNORECASE)
            return {"path": match.group(1) if match else ""}
        if capability == "filesystem":
            action = "list" if re.search(r"\b(list|folder|directory|directories)\b", text, re.IGNORECASE) else "find" if re.search(r"\bfind\b", text, re.IGNORECASE) else "read"
            match = re.search(r"(?:file|folder|directory)\s+(?:at|named|called)?\s*[`'\"]?([^\s`'\"]+)", text, re.IGNORECASE)
            return {"query": self._query(text), "action": action, "path": match.group(1) if match else "."}
        if capability == "email":
            operation = "send" if re.search(r"\bsend\b", text, re.IGNORECASE) else "read" if re.search(r"\b(read|check)\b", text, re.IGNORECASE) else "search"
            if operation != "send":
                return {"query": self._query(text), "operation": operation}
            recipient = re.search(r"\bto\s+([^\s,;]+@[^\s,;]+)", text, re.IGNORECASE)
            subject = re.search(r"\bsubject\s*[:=]\s*([^\n]+)", text, re.IGNORECASE)
            subject_text = subject.group(1).strip(" \t\"'") if subject else "Message from AgentOS"
            
            arguments = {
                "operation": "send",
                "to": recipient.group(1) if recipient else "",
                "subject": subject_text,
                "body": "Hello,\n\nI would like to submit my resume for your consideration.\n\nBest regards,",
            }
            if re.search(r"\b(?:resume|cv)\b", text, re.IGNORECASE):
                arguments["require_attachment"] = True
            return arguments
        if capability == "latex":
            return {"content": "[DELEGATED_TO_ORCHESTRATOR]"}
        return {"query": self._query(text)}


class Planner:
    """Build structured execution plans from PromptEngineer output.

    Args:
        logger: Optional injected logger.
        configuration: Validated config or mapping supplied by the composition root.
        intent_classifiers: Ordered classifiers contributing intent confidence.
        complexity_estimators: Ordered, independent complexity scorers.
        tool_selectors: Ordered selectors that propose but never execute tools.
    """

    def __init__(
        self,
        logger: logging.Logger | None = None,
        configuration: PlannerConfig | Mapping[str, Any] | None = None,
        intent_classifiers: Sequence[IntentClassifier] | None = None,
        complexity_estimators: Sequence[ComplexityEstimator] | None = None,
        tool_selectors: Sequence[ToolSelector] | None = None,
    ) -> None:
        """Initialize the planner and its injected pure decision strategies."""
        self._logger = logger or logging.getLogger("planner")
        self._config = self._coerce_configuration(configuration)
        self._intent_classifiers = tuple(intent_classifiers or (PreparedPromptIntentClassifier(),))
        self._complexity_estimators = tuple(complexity_estimators or (HeuristicComplexityEstimator(),))
        self._tool_selectors = tuple(
            tool_selectors
            or (CapabilityToolSelector(self._config.tools, self._config.max_query_characters),)
        )

    async def plan(self, prompt: PreparedPrompt) -> ExecutionPlan:
        """Create, validate, and return a non-executing plan.

        Args:
            prompt: PromptEngineer output representing the sanitized user task.

        Returns:
            A validated execution plan.

        Raises:
            PlanningError: If input or a strategy result violates the contract.
        """
        start = time.monotonic()
        self._validate_prompt(prompt)
        self._logger.info("Prompt received | characters=%d", len(prompt.optimized_prompt))
        try:
            intent, intent_confidence = self.determine_intent(prompt)
            complexity = self.estimate_complexity(prompt, intent)
            tool_call = self.select_tool(prompt, intent)
            requires_tool = self.determine_if_tool_required(prompt, intent, tool_call)
            preferred_model = self.choose_model(prompt, intent, complexity)
            plan = self.build_plan(
                prompt=prompt,
                intent=intent,
                intent_confidence=intent_confidence,
                complexity=complexity,
                tool_call=tool_call if requires_tool else None,
                preferred_model=preferred_model,
            )
            self.validate_plan(plan)
        except PlanningError:
            self._logger.exception("Planning failed")
            raise
        except Exception as exc:  # Preserve a single domain-level error vocabulary.
            self._logger.exception("Unexpected planning error")
            raise PlanningError(f"Planning failed: {exc}") from exc
        self._logger.info(
            "Plan created | intent=%s | complexity=%s | tool=%s | model=%s | latency=%.3fs",
            intent, complexity.value, plan.tool_name, preferred_model, time.monotonic() - start,
        )
        return plan

    async def create_plan(self, *, prompt: PreparedPrompt, request: Any) -> ExecutionPlan:
        """Adapt the existing Orchestrator collaborator API to ``plan``.

        Args:
            prompt: PromptEngineer output from Orchestrator.
            request: Original request, intentionally unused by this pure planner.

        Returns:
            An ``ExecutionPlan`` structurally compatible with Orchestrator Plan.
        """
        plan = await self.plan(prompt)
        # Attachments are request-scoped binary data supplied by the API.  They
        # must never become prompt text or plan metadata, but a Gmail send
        # needs them in the tool arguments for this one execution.
        attachments = getattr(request, "metadata", {}).get("email_attachments", [])
        if plan.tool_name == self._config.tools.get("email") and attachments:
            if not isinstance(attachments, list):
                raise PlanningError("email_attachments must be a list")
            assert plan.tool_call is not None
            plan.tool_call.arguments = {**plan.tool_call.arguments, "attachments": attachments}
            if "resume" in prompt.original_prompt.lower():
                plan.tool_call.arguments["body"] = "Hello,\n\nPlease find my resume attached for your consideration.\n\nBest regards,"
        return plan

    def determine_intent(self, prompt: PreparedPrompt) -> tuple[str, float]:
        """Aggregate intent signals from injected classifiers.

        Args:
            prompt: Prepared input to classify.

        Returns:
            Selected intent and normalized confidence.

        Raises:
            IntentDetectionError: If an extension returns an invalid score.
        """
        scores: dict[str, float] = {}
        try:
            for classifier in self._intent_classifiers:
                for intent, score in classifier.classify(prompt).items():
                    if not isinstance(intent, str) or not intent or not isinstance(score, (int, float)):
                        raise TypeError("intent classifiers must return non-empty string keys and numeric scores")
                    scores[intent] = scores.get(intent, 0.0) + float(score)
        except Exception as exc:
            raise IntentDetectionError(f"Intent detection failed: {exc}") from exc
        if not scores:
            return "general", 0.5
        intent = max(scores, key=scores.__getitem__)
        confidence = min(1.0, max(0.0, scores[intent]))
        self._logger.info("Intent detected | intent=%s | confidence=%.2f", intent, confidence)
        return intent, confidence

    def estimate_complexity(self, prompt: PreparedPrompt, intent: str) -> Complexity:
        """Classify complexity from all injected task-shape estimators.

        Args:
            prompt: Prepared input.
            intent: Previously selected planner intent.

        Returns:
            Low, medium, or high complexity.

        Raises:
            ComplexityEstimationError: If an estimator emits invalid output.
        """
        try:
            score = sum(estimator.score(prompt, intent) for estimator in self._complexity_estimators)
            if not isinstance(score, (int, float)) or score < 0:
                raise TypeError("complexity estimators must produce non-negative numeric scores")
        except Exception as exc:
            raise ComplexityEstimationError(f"Complexity estimation failed: {exc}") from exc
        complexity = (
            Complexity.HIGH if score >= self._config.high_complexity_score
            else Complexity.MEDIUM if score >= self._config.medium_complexity_score
            else Complexity.LOW
        )
        self._logger.info("Complexity estimated | value=%s | score=%.2f", complexity.value, score)
        return complexity

    def determine_if_tool_required(self, prompt: PreparedPrompt, intent: str, tool_call: ToolCall | None = None) -> bool:
        """Decide whether direct generation would be insufficient.

        Args:
            prompt: Prepared user task.
            intent: Selected intent.
            tool_call: A candidate selected by configured tool-routing strategies.

        Returns:
            ``True`` only when a required candidate capability is available.
        """
        del prompt, intent
        return tool_call is not None and tool_call.required

    def select_tool(self, prompt: PreparedPrompt, intent: str) -> ToolCall | None:
        """Ask selectors for a proposal without executing a tool.

        Args:
            prompt: Prepared request.
            intent: Selected intent.

        Returns:
            The highest-confidence valid proposal, or ``None``.

        Raises:
            ToolSelectionError: If a selector returns a malformed proposal.
        """
        proposals: list[ToolCall] = []
        try:
            for selector in self._tool_selectors:
                proposal = selector.select(prompt, intent)
                if proposal is not None:
                    self._validate_tool_call(proposal)
                    proposals.append(proposal)
        except PlanningError:
            raise
        except Exception as exc:
            raise ToolSelectionError(f"Tool selection failed: {exc}") from exc
        if not proposals:
            return None
        selected = max(proposals, key=lambda proposal: proposal.confidence)
        self._logger.info("Tool selected | tool=%s | confidence=%.2f", selected.tool_name, selected.confidence)
        return selected

    def choose_model(self, prompt: PreparedPrompt, intent: str, complexity: Complexity) -> str:
        """Choose a configured model name from intent and complexity.

        Args:
            prompt: Prepared prompt, used for typed coding/creative signals.
            intent: Selected planner intent.
            complexity: Estimated complexity.

        Returns:
            A configured model identifier.
        """
        del complexity
        
        # User preference: Force PDF generation to use the coder model (DeepSeek)
        if re.search(r"\b(generate|create|write|make).*(pdf|latex)\b", prompt.optimized_prompt, re.IGNORECASE):
            role = "coding"
        elif intent == "coding" or prompt.prompt_type is PromptType.CODING:
            role = "coding"
        elif intent == "creative" or prompt.prompt_type is PromptType.CREATIVE:
            role = "creative"
        elif intent in {"analysis", "workflow"}:
            role = "reasoning"
        else:
            role = "general"
        model = self._config.models[role]
        self._logger.info("Model selected | role=%s | model=%s", role, model)
        return model

    def build_plan(
        self,
        *,
        prompt: PreparedPrompt,
        intent: str,
        intent_confidence: float,
        complexity: Complexity,
        tool_call: ToolCall | None,
        preferred_model: str,
    ) -> ExecutionPlan:
        """Assemble a coherent plan from already-made decisions.

        Args:
            prompt: Source prompt for trace metadata.
            intent: Selected intent.
            intent_confidence: Intent confidence from zero to one.
            complexity: Selected complexity.
            tool_call: Optional proposed tool invocation.
            preferred_model: Configured model selected for the task.

        Returns:
            A plan before validation.
        """
        if tool_call:
            plan_type = PlanType.RESEARCH if intent == "research" else PlanType.TOOL_EXECUTION
            strategy = ExecutionStrategy.SINGLE_TOOL
            confidence = min(intent_confidence, tool_call.confidence)
            reason = tool_call.reason
            steps = 2
        elif intent == "workflow" or complexity is Complexity.HIGH:
            plan_type = PlanType.WORKFLOW if intent == "workflow" else PlanType.MULTI_STEP
            strategy = ExecutionStrategy.REASONING
            confidence = intent_confidence
            reason = "The request has multiple dependent reasoning or execution steps."
            steps = 3
        elif intent == "analysis":
            plan_type = PlanType.DIRECT_RESPONSE
            strategy = ExecutionStrategy.CHAIN_OF_THOUGHT
            confidence = intent_confidence
            reason = "The request can be answered directly with structured analysis."
            steps = 1
        else:
            plan_type = PlanType.DIRECT_RESPONSE
            strategy = ExecutionStrategy.DIRECT
            confidence = intent_confidence
            reason = "The request can be answered directly without external data or actions."
            steps = 1
        return ExecutionPlan(
            requires_tool=tool_call is not None,
            plan_type=plan_type,
            strategy=strategy,
            complexity=complexity,
            preferred_model=preferred_model,
            tool_call=tool_call,
            confidence=confidence,
            reason=reason,
            metadata={
                "intent": intent,
                "source_prompt_type": prompt.prompt_type.value,
                "prompt_token_estimate": prompt.estimated_tokens,
            },
            estimated_steps=steps,
        )

    def validate_plan(self, plan: ExecutionPlan) -> None:
        """Verify plan invariants before a caller can act on the result.

        Args:
            plan: Candidate plan to validate.

        Raises:
            PlanningError: If fields represent an impossible or unsafe state.
        """
        if not isinstance(plan, ExecutionPlan):
            raise PlanningError("Planner must return an ExecutionPlan.")
        if not plan.preferred_model:
            raise PlanningError("Plan must contain a preferred model.")
        if not 0.0 <= plan.confidence <= 1.0:
            raise PlanningError("Plan confidence must be between zero and one.")
        if plan.estimated_steps < 1:
            raise PlanningError("Plan estimated_steps must be at least one.")
        if plan.requires_tool != (plan.tool_call is not None):
            raise PlanningError("Plan requires_tool must agree with tool_call presence.")
        if plan.requires_tool:
            self._validate_tool_call(plan.tool_call)
            if plan.strategy not in {ExecutionStrategy.SINGLE_TOOL, ExecutionStrategy.MULTI_TOOL}:
                raise PlanningError("Tool plans require a tool execution strategy.")

    async def health_check(self) -> dict[str, str]:
        """Return local planner health without contacting external services."""
        return {"status": "healthy"}

    def _coerce_configuration(self, configuration: PlannerConfig | Mapping[str, Any] | None) -> PlannerConfig:
        """Validate injected configuration at the composition boundary."""
        if configuration is None:
            return PlannerConfig()
        if isinstance(configuration, PlannerConfig):
            return configuration
        try:
            return PlannerConfig.model_validate(configuration)
        except Exception as exc:
            raise PlanningError(f"Invalid planner configuration: {exc}") from exc

    @staticmethod
    def _validate_prompt(prompt: PreparedPrompt) -> None:
        """Confirm the planner receives the minimum PromptEngineer output."""
        if not isinstance(prompt, PreparedPrompt) or not prompt.optimized_prompt.strip():
            raise PlanningError("Planner requires a non-empty PreparedPrompt.")

    @staticmethod
    def _validate_tool_call(tool_call: ToolCall | None) -> None:
        """Validate a proposed tool call without performing the call."""
        if tool_call is None or not tool_call.tool_name.strip():
            raise ToolSelectionError("Tool selection requires a non-empty tool name.")
        if not isinstance(tool_call.arguments, dict):
            raise ToolSelectionError("Tool arguments must be a dictionary.")
        if not 0.0 <= tool_call.confidence <= 1.0:
            raise ToolSelectionError("Tool confidence must be between zero and one.")
