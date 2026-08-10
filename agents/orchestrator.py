"""
orchestrator.py

The Orchestrator is the coordination brain of the AI Operating System.

It owns the *workflow* of turning a user message into a final answer:

    User -> Orchestrator -> PromptEngineer -> Planner -> (LLM | MCP Tool)
         -> [LLM final answer if a tool ran] -> User

It contains NO business logic of its own:
    - It never rewrites, optimizes, or engineers prompts itself
      (that's PromptEngineer's job).
    - It never decides which tool to call or how to plan a task
      (that's Planner's job).
    - It never executes MCP/tool logic itself (that's MCPClient's job,
      not yet implemented -- only the interface is defined here).
    - It never talks to Ollama or any LLM SDK directly (that's
      LLMManager's job).

Every collaborator is injected via the constructor. The Orchestrator
does not instantiate LLMManager, Planner, PromptEngineer, MemoryManager,
or MCPClient itself -- this keeps it trivially testable (inject fakes)
and keeps construction/configuration concerns entirely outside this file.

Python: 3.12+
"""

from __future__ import annotations

import logging
import time
import uuid
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Protocol, runtime_checkable

from pydantic import BaseModel, Field


# ============================================================================
# Logging
# ============================================================================

logger = logging.getLogger("orchestrator")
if not logger.handlers:
    # Only attach a handler if the host application hasn't already
    # configured logging -- a library module should never clobber a
    # parent app's logging setup.
    _handler = logging.StreamHandler()
    _formatter = logging.Formatter(
        "%(asctime)s | %(levelname)-8s | %(name)s | %(message)s"
    )
    _handler.setFormatter(_formatter)
    logger.addHandler(_handler)
    logger.setLevel(logging.INFO)


# ============================================================================
# Custom Exceptions
# ============================================================================

class OrchestratorError(Exception):
    """
    Base exception for all orchestration failures.

    All other exceptions in this module inherit from this, so calling
    code can catch `OrchestratorError` as a single catch-all. In normal
    operation the Orchestrator does not let these escape `process()` --
    they are caught internally and converted into a failed
    `AgentResponse` -- but they remain real exception types so internal
    helper methods have a precise vocabulary to raise, and so tests can
    assert on specific failure modes.
    """


class PromptPreparationError(OrchestratorError):
    """Raised when the PromptEngineer collaborator fails to prepare a prompt."""


class PlanningError(OrchestratorError):
    """Raised when the Planner collaborator fails to produce a plan."""


class ToolExecutionError(OrchestratorError):
    """Raised when tool execution (via MCPClient) fails.

    Also raised by the current placeholder `_execute_tool()` if a plan
    requests a tool while no `MCPClient` has been injected -- this is a
    configuration error, not a "no logic implemented" silent no-op.
    """


class GenerationError(OrchestratorError):
    """Raised when the LLMManager collaborator fails to generate an answer."""


# ============================================================================
# Request / Response Models
# ============================================================================

class AgentRequest(BaseModel):
    """
    Inbound request to the Orchestrator, representing one user turn.

    This is the *only* shape the Orchestrator accepts as input. It is
    deliberately transport-agnostic (no Flask, no HTTP concepts) so the
    same Orchestrator can be driven by an API gateway, a CLI, a test
    harness, or a future queue-based worker without modification.

    Attributes:
        message: The raw user message/prompt for this turn.
        user_id: Identifier of the user issuing the request. Used for
            logging/correlation and forwarded to Memory (when present);
            the Orchestrator does not interpret or validate it beyond
            presence.
        session_id: Identifier of the conversation/session this
            message belongs to. Used for correlation and forwarded to
            Memory/Planner; the Orchestrator does not manage session
            lifecycle itself.
        metadata: Free-form, caller-supplied context (e.g. client
            locale, feature flags, routing hints). The Orchestrator
            passes this through to collaborators without inspecting
            its contents -- interpreting metadata is business logic
            that belongs to Planner/PromptEngineer, not here.
        stream: Whether the caller wants a streaming response. Reserved
            for future streaming support (see module docstring's
            "Future Compatibility" section); `process()` does not yet
            branch on this, but the field exists now so the contract
            is stable ahead of that implementation.
    """

    message: str = Field(..., min_length=1, description="The user's message for this turn.")
    user_id: str = Field(..., description="Identifier of the requesting user.")
    session_id: str = Field(..., description="Identifier of the conversation/session.")
    metadata: Dict[str, Any] = Field(default_factory=dict)
    stream: bool = Field(default=False)


class AgentResponse(BaseModel):
    """
    Outbound response from the Orchestrator, representing one turn's result.

    This is the *only* shape `process()` ever returns. It intentionally
    represents both success and failure in a single type (rather than
    raising for every failure) because most failures here -- a tool
    timing out, an LLM error -- are recoverable at the API layer and
    should not require exception-based control flow for every call site.

    Attributes:
        success: Whether the turn completed successfully end-to-end.
        message: The final answer text to show the user. Empty on failure.
        model: The model name that produced the final answer, if known.
        tool_used: Name of the tool invoked during this turn, if any.
            None when no tool was needed.
        latency: Total wall-clock seconds `process()` took for this turn.
        metadata: Free-form diagnostic/trace metadata (e.g. which plan
            steps ran, request_id for log correlation). Never contains
            secrets or raw provider payloads.
        error: Human-readable error message, populated only when
            `success` is False.
    """

    success: bool
    message: str = ""
    model: Optional[str] = None
    tool_used: Optional[str] = None
    latency: float = 0.0
    metadata: Dict[str, Any] = Field(default_factory=dict)
    error: Optional[str] = None

    model_config = {"frozen": True}


# ============================================================================
# Internal Value Objects
# ============================================================================

@dataclass(slots=True)
class PreparedPrompt:
    """
    Result of prompt preparation, as produced by `PromptEngineer`.

    Kept as an internal dataclass (rather than trusting an untyped dict
    from the collaborator) so the Orchestrator has a stable, typed
    contract to code against even before `PromptEngineer`'s own return
    type is finalized -- `_prepare_prompt()` is the single seam where
    that adaptation happens.

    Attributes:
        system_prompt: Optional system instruction to send to the LLM.
        user_prompt: The (possibly rewritten/optimized) user prompt.
        engineering_metadata: Opaque diagnostic info from PromptEngineer,
            passed through to the final response's metadata for tracing.
    """

    user_prompt: str
    system_prompt: Optional[str] = None
    engineering_metadata: Dict[str, Any] = field(default_factory=dict)


@dataclass(slots=True)
class Plan:
    """
    Result of planning, as produced by `Planner`.

    Attributes:
        requires_tool: Whether this plan calls for a tool invocation
            before an answer can be produced.
        tool_name: Name of the tool to invoke, if `requires_tool` is True.
            Never hardcoded/inspected by the Orchestrator beyond passing
            it through to `_execute_tool()`.
        tool_arguments: Arguments to pass to the tool, if applicable.
        reasoning: Optional human-readable planning rationale, useful
            for logs/tracing; not shown to the end user.
        planning_metadata: Opaque diagnostic info from Planner, passed
            through to the final response's metadata.
    """

    requires_tool: bool
    tool_name: Optional[str] = None
    tool_arguments: Dict[str, Any] = field(default_factory=dict)
    reasoning: Optional[str] = None
    planning_metadata: Dict[str, Any] = field(default_factory=dict)


@dataclass(slots=True)
class ToolResult:
    """
    Result of a tool execution via `MCPClient`.

    Attributes:
        success: Whether the tool executed successfully.
        output: The tool's raw output (already domain-decoded by the
            MCP layer); the Orchestrator treats this as opaque data to
            hand back to the LLM, never as something to interpret itself.
        tool_name: Name of the tool that was executed.
        error: Human-readable error message if `success` is False.
    """

    success: bool
    output: Any = None
    tool_name: Optional[str] = None
    error: Optional[str] = None


# ============================================================================
# Collaborator Protocols (Dependency Injection boundaries)
# ============================================================================
#
# These Protocols define the *only* surface the Orchestrator is allowed
# to depend on for each collaborator. Using structural typing (Protocol)
# rather than importing the concrete classes means:
#   - orchestrator.py has zero import-time coupling to planner.py,
#     prompt_engineer.py, memory.py, or mcp_client.py's internals.
#   - Any object satisfying the shape can be injected -- production
#     implementations, test doubles, or future alternate implementations
#     (multiple planners, multiple MCP servers) alike.
#   - The Orchestrator's actual dependency surface is self-documenting
#     from this file alone.
#
# The real llm_manager.py, planner.py, prompt_engineer.py, memory.py,
# and mcp_client.py are expected to structurally satisfy these
# Protocols; nothing here requires them to explicitly inherit from
# these classes.
# ============================================================================

@runtime_checkable
class LLMManagerProtocol(Protocol):
    """Minimal surface of `LLMManager` the Orchestrator depends on."""

    async def chat(
        self,
        user_prompt: str,
        *,
        system_prompt: Optional[str] = None,
        history: Optional[List[Any]] = None,
        model_name: Optional[str] = None,
        **kwargs: Any,
    ) -> Any:
        """Generate a conversational response. Returns an LLMResponse-like object
        exposing at least `.success`, `.content`, `.model`, `.error`."""
        ...

    async def health_check(self) -> bool:
        """Return True if the LLM backend is reachable."""
        ...


@runtime_checkable
class PlannerProtocol(Protocol):
    """Minimal surface of `Planner` the Orchestrator depends on."""

    async def create_plan(
        self,
        *,
        prompt: PreparedPrompt,
        request: AgentRequest,
    ) -> Plan:
        """Produce a `Plan` describing whether/which tool is needed."""
        ...

    async def health_check(self) -> bool:
        """Return True if the planner is operational."""
        ...


@runtime_checkable
class PromptEngineerProtocol(Protocol):
    """Minimal surface of `PromptEngineer` the Orchestrator depends on."""

    async def prepare(self, request: AgentRequest) -> PreparedPrompt:
        """Transform a raw `AgentRequest` into a `PreparedPrompt`."""
        ...

    async def health_check(self) -> bool:
        """Return True if the prompt engineer is operational."""
        ...


@runtime_checkable
class MCPClientProtocol(Protocol):
    """
    Minimal surface a future `MCPClient` must expose.

    NOTE: No MCP logic is implemented in this file. This Protocol only
    defines the interface the Orchestrator will call through once an
    `MCPClient` implementation exists; `_execute_tool()` below is a
    placeholder that delegates to this interface when a client is
    injected, and raises a clear configuration error otherwise.
    """

    async def execute_tool(
        self,
        tool_name: str,
        arguments: Dict[str, Any],
    ) -> ToolResult:
        """Execute a named tool with the given arguments."""
        ...

    async def health_check(self) -> bool:
        """Return True if the MCP layer is reachable."""
        ...


@runtime_checkable
class MemoryManagerProtocol(Protocol):
    """
    Minimal surface a future `MemoryManager` must expose.

    Entirely optional today: the Orchestrator functions correctly with
    `memory=None`. When present, it is used only to fetch prior
    conversation history for the current session and, optionally,
    persist the completed turn -- the Orchestrator does not decide
    *how* memory is stored, summarized, or retrieved.
    """

    async def get_history(self, session_id: str) -> List[Any]:
        """Return prior conversation turns for the given session."""
        ...

    async def append_turn(
        self,
        session_id: str,
        *,
        user_message: str,
        assistant_message: str,
    ) -> None:
        """Persist the completed turn to memory."""
        ...

    async def health_check(self) -> bool:
        """Return True if the memory backend is reachable."""
        ...


# ============================================================================
# Orchestrator
# ============================================================================

class Orchestrator:
    """
    Coordinates a single user turn across PromptEngineer, Planner,
    LLMManager, and (optionally) MCPClient / MemoryManager.

    Responsibility (and nothing more): sequencing calls to its
    collaborators in the fixed workflow below, handling their failures
    gracefully, and returning a normalized `AgentResponse`. It contains
    NO business logic:

        - It never optimizes or rewrites prompts (PromptEngineer's job).
        - It never decides which tool to call, or whether one is needed
          (Planner's job).
        - It never executes tool/MCP logic itself (MCPClient's job --
          not yet implemented; only the interface is wired here).
        - It never talks to an LLM SDK or Ollama directly (LLMManager's
          job).

    Workflow::

        User
          -> Orchestrator
          -> PromptEngineer   (_prepare_prompt)
          -> Planner          (_plan)
          -> requires_tool?
               no  -> LLMManager                (_generate_answer)
               yes -> MCPClient                 (_execute_tool)
                      -> LLMManager (with tool result) (_generate_tool_answer)
          -> AgentResponse
          -> User

    Dependency Injection:
        Every collaborator is received via the constructor. The
        Orchestrator never constructs `LLMManager`, `Planner`,
        `PromptEngineer`, `MemoryManager`, or `MCPClient` itself --
        this is the caller's (composition root's) responsibility. This
        keeps the Orchestrator trivially unit-testable with fake
        collaborators and keeps all configuration concerns (which
        model, which planner strategy, which MCP servers) entirely
        outside this file.

    Future Compatibility:
        The collaborator types here are `Protocol`s, not concrete
        classes, so:
            - Multiple planners: inject a `Planner` implementation that
              itself fans out to sub-planners; the Orchestrator is
              unaware of the fan-out.
            - Multiple LLMs: `LLMManager` already supports multiple
              registered models; the Orchestrator only ever calls
              `llm_manager.chat(...)` and lets the manager (or a future
              routing layer inside it) pick the model.
            - Multiple MCP servers: inject an `MCPClient` implementation
              that itself routes `execute_tool()` calls across servers.
            - Memory / multi-agent routing / human approval / streaming:
              extension points are noted inline at the relevant methods
              (`memory` optionality, `stream` field on `AgentRequest`,
              `_plan`'s `Plan` shape) without being implemented here.

    Thread-safety:
        A single `Orchestrator` instance is intended to be used within
        a single asyncio event loop, shared across concurrent
        `process()` calls (it holds no per-request mutable state on
        `self`). Collaborators injected into it are responsible for
        their own concurrency safety.
    """

    def __init__(
        self,
        llm_manager: LLMManagerProtocol,
        planner: PlannerProtocol,
        prompt_engineer: PromptEngineerProtocol,
        memory: Optional[MemoryManagerProtocol] = None,
        mcp_client: Optional[MCPClientProtocol] = None,
        attachment_store: Any | None = None,
    ) -> None:
        """
        Initialize the Orchestrator with its collaborators.

        No collaborator is instantiated here -- all are injected. This
        constructor performs no I/O; it only wires references, so
        constructing an `Orchestrator` is always cheap and side-effect
        free (useful for tests and for fast application startup).

        Args:
            llm_manager: Provides all LLM generation (`chat`, etc.).
                Required -- the Orchestrator cannot function without an
                LLM to eventually produce an answer.
            planner: Decides whether a tool is needed and which one.
                Required.
            prompt_engineer: Prepares/optimizes the prompt before
                planning and generation. Required.
            memory: Optional conversation memory. When `None`, the
                Orchestrator proceeds without prior history and does
                not attempt to persist turns -- this is a valid,
                fully-supported configuration, not a degraded mode.
            mcp_client: Optional tool-execution client. When `None`,
                any plan that requests a tool results in a
                `ToolExecutionError` (surfaced as a failed
                `AgentResponse`, not a crash) rather than the
                Orchestrator silently skipping the tool step.
        """
        self._llm_manager = llm_manager
        self._planner = planner
        self._prompt_engineer = prompt_engineer
        self._memory = memory
        self._mcp_client = mcp_client
        self._attachment_store = attachment_store
        self._logger = logger

        self._logger.info(
            "Orchestrator initialized | memory=%s | mcp_client=%s",
            "enabled" if memory is not None else "disabled",
            "enabled" if mcp_client is not None else "disabled",
        )

    # ------------------------------------------------------------------
    # Main Entry Point
    # ------------------------------------------------------------------

    async def process(self, request: AgentRequest) -> AgentResponse:
        """
        Process a single user turn end-to-end and return the final response.

        This is the *only* public entry point callers (API gateway,
        CLI, etc.) should use. It sequences: prompt preparation ->
        planning -> (LLM answer | tool execution + LLM tool answer),
        and never lets an internal exception escape -- every failure
        mode is caught and converted into a failed `AgentResponse`, so
        callers never need to wrap `process()` in their own try/except
        to keep the platform running.

        Args:
            request: The `AgentRequest` describing this turn.

        Returns:
            An `AgentResponse`. `success=False` with a populated
            `error` on any failure; this method does not raise.
        """
        request_id = str(uuid.uuid4())
        start_time = self._start_timer()
        self._log_request(request, request_id)

        try:
            # Step 1: Prompt preparation. This is the ONLY place prompt
            # content is transformed -- the Orchestrator passes the raw
            # request in and trusts PromptEngineer's output verbatim,
            # rather than second-guessing or further editing it, to
            # keep prompt-optimization logic in exactly one place.
            prepared_prompt = await self._prepare_prompt(request, request_id)

            # Step 2: Planning. The Orchestrator does not interpret
            # *why* a tool is or isn't needed -- it only branches on
            # the boolean `requires_tool` the Planner returns.
            plan = await self._plan(prepared_prompt, request, request_id)

            if plan.requires_tool:
                response = await self._handle_tool_path(
                    prepared_prompt, plan, request, request_id
                )
            else:
                response = await self._handle_direct_path(
                    prepared_prompt, request, request_id
                )

            latency = self._measure_latency(start_time)
            final_response = response.model_copy(update={"latency": latency})

            # Step 3: Optional memory persistence. Memory is entirely
            # optional and its absence is not an error path -- when
            # present, we persist best-effort and never let a memory
            # failure invalidate an otherwise-successful turn.
            await self._persist_to_memory(request, final_response, request_id)

            self._log_response(final_response, request_id)
            return final_response

        except OrchestratorError as exc:
            # Known, well-typed failure from one of our collaborators
            # (prompt prep, planning, tool execution, or generation).
            # These are expected operational failures, not bugs -- log
            # at error level and return a clean failed response.
            latency = self._measure_latency(start_time)
            self._logger.error(
                "[%s] process failed | %s | latency=%.3fs",
                request_id, exc, latency,
            )
            failed_response = AgentResponse(
                success=False,
                error=str(exc),
                latency=latency,
                metadata={"request_id": request_id},
            )
            self._log_response(failed_response, request_id)
            return failed_response

        except Exception as exc:  # noqa: BLE001 - last line of defense
            # Anything NOT already wrapped as an OrchestratorError is
            # an unexpected failure (e.g. a bug in a collaborator, or a
            # collaborator raising a type we didn't anticipate). We
            # still never crash the caller -- the platform's uptime
            # should not depend on every collaborator being perfectly
            # well-behaved.
            latency = self._measure_latency(start_time)
            self._logger.exception(
                "[%s] process failed with unexpected error | latency=%.3fs",
                request_id, latency,
            )
            failed_response = AgentResponse(
                success=False,
                error=f"Unexpected orchestration error: {exc}",
                latency=latency,
                metadata={"request_id": request_id},
            )
            self._log_response(failed_response, request_id)
            return failed_response

    # ------------------------------------------------------------------
    # Workflow Branches
    # ------------------------------------------------------------------

    async def _handle_direct_path(
        self,
        prepared_prompt: PreparedPrompt,
        request: AgentRequest,
        request_id: str,
    ) -> AgentResponse:
        """
        Handle the no-tool-needed branch: go straight to the LLM.

        Args:
            prepared_prompt: Output of `_prepare_prompt()`.
            request: The original `AgentRequest`.
            request_id: Correlation ID for logging.

        Returns:
            An `AgentResponse` built from the LLM's answer.

        Raises:
            GenerationError: If `LLMManager` fails to produce an answer.
        """
        answer = await self._generate_answer(prepared_prompt, request, request_id)
        return AgentResponse(
            success=True,
            message=answer.content,
            model=getattr(answer, "model", None),
            tool_used=None,
            metadata={
                "request_id": request_id,
                **prepared_prompt.engineering_metadata,
            },
        )

    async def _handle_tool_path(
        self,
        prepared_prompt: PreparedPrompt,
        plan: Plan,
        request: AgentRequest,
        request_id: str,
    ) -> AgentResponse:
        """
        Handle the tool-needed branch: execute the tool, then let the
        LLM produce a final answer grounded in the tool's result.

        Args:
            prepared_prompt: Output of `_prepare_prompt()`.
            plan: Output of `_plan()`, with `requires_tool=True`.
            request: The original `AgentRequest`.
            request_id: Correlation ID for logging.

        Returns:
            An `AgentResponse` built from the LLM's tool-grounded answer.

        Raises:
            ToolExecutionError: If tool execution fails, or if no
                `MCPClient` is configured.
            GenerationError: If `LLMManager` fails to produce the final
                tool-grounded answer.
        """
        if plan.tool_name == "gmail" and plan.tool_arguments.get("operation") == "send":
            arguments, draft_model = await self._prepare_email_send(plan, prepared_prompt, request, request_id)
            tool_result = await self._execute_tool(plan, request_id, arguments=arguments)
            return AgentResponse(
                success=True,
                message=f"Email sent to {arguments['to']} with subject: {arguments['subject']}",
                model=draft_model,
                tool_used="gmail",
                metadata={"request_id": request_id, "email_sent": True, "recipient": arguments["to"]},
            )
        if plan.tool_name == "latex":
            arguments, draft_model = await self._prepare_latex_pdf(plan, prepared_prompt, request, request_id)
            tool_result = await self._execute_tool(plan, request_id, arguments=arguments)
            return AgentResponse(
                success=True,
                message=f"PDF generated successfully and saved at {tool_result.output.get('pdf_path', 'unknown location')}",
                model=draft_model,
                tool_used="latex",
                metadata={"request_id": request_id, "pdf_generated": True, "pdf_path": tool_result.output.get("pdf_path")},
            )
        tool_result = await self._execute_tool(plan, request_id)
        answer = await self._generate_tool_answer(
            prepared_prompt, tool_result, request, request_id
        )
        return AgentResponse(
            success=True,
            message=answer.content,
            model=getattr(answer, "model", None),
            tool_used=tool_result.tool_name,
            metadata={
                "request_id": request_id,
                "plan_reasoning": plan.reasoning,
                "tool_output": tool_result.output,
                **prepared_prompt.engineering_metadata,
                **plan.planning_metadata,
            },
        )

    # ------------------------------------------------------------------
    # Collaborator Calls
    # ------------------------------------------------------------------

    async def _prepare_prompt(
        self, request: AgentRequest, request_id: str
    ) -> PreparedPrompt:
        """
        Delegate prompt preparation to `PromptEngineer`.

        The Orchestrator does not know or care *how* the prompt is
        prepared (few-shot injection, system prompt selection, style
        rewriting, etc.) -- it only knows it must call PromptEngineer
        before planning, and that the result is a `PreparedPrompt`.

        Args:
            request: The original `AgentRequest`.
            request_id: Correlation ID for logging.

        Returns:
            A `PreparedPrompt` ready to be handed to the Planner and
            (eventually) the LLM.

        Raises:
            PromptPreparationError: If `PromptEngineer` fails.
        """
        self._logger.info("[%s] prompt preparation start", request_id)
        try:
            prepared = await self._prompt_engineer.prepare(request)
        except Exception as exc:  # noqa: BLE001
            self._logger.error(
                "[%s] prompt preparation failed | %s", request_id, exc
            )
            raise PromptPreparationError(
                f"Prompt preparation failed: {exc}"
            ) from exc
        self._logger.info("[%s] prompt preparation complete", request_id)
        return prepared

    async def _plan(
        self,
        prepared_prompt: PreparedPrompt,
        request: AgentRequest,
        request_id: str,
    ) -> Plan:
        """
        Delegate planning to `Planner`.

        The Orchestrator never decides tool routing itself -- it only
        reads the resulting `Plan.requires_tool` flag to choose which
        branch of the workflow to take.

        Args:
            prepared_prompt: Output of `_prepare_prompt()`.
            request: The original `AgentRequest`.
            request_id: Correlation ID for logging.

        Returns:
            A `Plan` describing whether a tool is needed and, if so, which.

        Raises:
            PlanningError: If `Planner` fails.
        """
        self._logger.info("[%s] planning start", request_id)
        try:
            plan = await self._planner.create_plan(
                prompt=prepared_prompt, request=request
            )
        except Exception as exc:  # noqa: BLE001
            self._logger.error("[%s] planning failed | %s", request_id, exc)
            raise PlanningError(f"Planning failed: {exc}") from exc

        self._logger.info(
            "[%s] planning decision | requires_tool=%s | tool=%s",
            request_id, plan.requires_tool, plan.tool_name,
        )
        return plan

    async def _execute_tool(self, plan: Plan, request_id: str, *, arguments: Dict[str, Any] | None = None) -> ToolResult:
        """
        Execute the tool named by `plan` via `MCPClient`.

        This is a PLACEHOLDER integration point: no MCP logic lives
        here or anywhere in this file. This method's only job is to
        (a) confirm an `MCPClient` is actually configured, and (b)
        delegate to it, translating failures into `ToolExecutionError`.
        The Orchestrator does not know what the tool does, how it's
        invoked transport-wise, or how to interpret its raw output --
        it treats `ToolResult.output` as opaque data to forward to the
        LLM.

        Args:
            plan: A `Plan` with `requires_tool=True` and a populated
                `tool_name`.
            request_id: Correlation ID for logging.

        Returns:
            A `ToolResult` describing the outcome of the tool call.

        Raises:
            ToolExecutionError: If no `MCPClient` is configured, if
                `plan.tool_name` is missing despite `requires_tool=True`
                (a contract violation from the Planner), or if the
                underlying tool execution fails.
        """
        if plan.tool_name is None:
            # A Planner that sets requires_tool=True without a tool_name
            # has violated its own contract -- this is a configuration
            # bug in a collaborator, not a transient failure, so we
            # fail loudly rather than guessing a default tool.
            raise ToolExecutionError(
                "Plan indicates a tool is required but no tool_name was provided."
            )

        if self._mcp_client is None:
            # No MCP integration is implemented yet (per spec). Rather
            # than silently skipping the tool step and returning a
            # possibly-wrong direct answer, we surface this clearly so
            # operators know tool-dependent requests cannot yet be
            # fully served.
            raise ToolExecutionError(
                f"Plan requires tool '{plan.tool_name}' but no MCPClient "
                "is configured on this Orchestrator."
            )

        self._logger.info(
            "[%s] tool execution start | tool=%s", request_id, plan.tool_name
        )
        try:
            result = await self._mcp_client.execute_tool(
                plan.tool_name, arguments if arguments is not None else plan.tool_arguments
            )
        except Exception as exc:  # noqa: BLE001
            self._logger.error(
                "[%s] tool execution failed | tool=%s | %s",
                request_id, plan.tool_name, exc,
            )
            raise ToolExecutionError(
                f"Execution of tool '{plan.tool_name}' failed: {exc}"
            ) from exc

        if not result.success:
            self._logger.error(
                "[%s] tool reported failure | tool=%s | %s",
                request_id, plan.tool_name, result.error,
            )
            raise ToolExecutionError(
                f"Tool '{plan.tool_name}' reported failure: {result.error}"
            )

        self._logger.info(
            "[%s] tool execution complete | tool=%s", request_id, plan.tool_name
        )
        return result

    async def _prepare_email_send(
        self,
        plan: Plan,
        prepared_prompt: PreparedPrompt,
        request: AgentRequest,
        request_id: str,
    ) -> tuple[Dict[str, Any], str | None]:
        """Draft a mail with DeepSeek using prior session context, then attach the saved CV.

        The planner selects the action and delivery fields only.  The model is
        responsible for the natural-language body, with conversation memory
        providing the earlier resume analysis.  This prevents brittle regexes
        from pretending to know the content of a user's CV.
        """
        arguments = dict(plan.tool_arguments)
        if not arguments.get("to"):
            raise ToolExecutionError("Email recipient is missing from the request.")
        if arguments.get("require_attachment"):
            if self._attachment_store is None:
                raise ToolExecutionError("No session attachment store is configured; upload the resume again before sending.")
            attachment = await self._attachment_store.latest_pdf(request.session_id)
            if attachment is None:
                raise ToolExecutionError("No resume PDF is available in this session. Upload the resume, then ask to send it.")
            arguments["attachments"] = [attachment]
        history = await self._get_history_if_available(request.session_id)
        drafting_prompt = (
            "Write the body of an email based on the user's request. "
            "Use the prior conversation as context to determine what content should be sent. "
            "If the user asks to send a previous response or explanation, include that content accurately. "
            "Do not include a subject line, greeting metadata, or Markdown formatting.\n\n"
            f"Latest request: {prepared_prompt.original_prompt}"
        )
        try:
            draft = await self._llm_manager.chat(
                drafting_prompt,
                system_prompt="You are an accurate professional email-writing assistant.",
                history=history,
                model_name="deepseek-r1:8b",
            )
        except Exception as exc:
            raise GenerationError(f"DeepSeek email drafting failed: {exc}") from exc
        if not getattr(draft, "success", False) or not str(getattr(draft, "content", "")).strip():
            raise GenerationError(f"DeepSeek email drafting failed: {getattr(draft, 'error', 'empty draft')}")
        arguments["body"] = str(draft.content).strip()
        return arguments, getattr(draft, "model", None)

    async def _prepare_latex_pdf(
        self,
        plan: Plan,
        prepared_prompt: PreparedPrompt,
        request: AgentRequest,
        request_id: str,
    ) -> tuple[Dict[str, Any], str | None]:
        """Draft LaTeX source code with DeepSeek, avoiding complex JSON encoding issues in the planner."""
        arguments = dict(plan.tool_arguments)
        history = await self._get_history_if_available(request.session_id)
        
        drafting_prompt = (
            "Write ONLY the raw LaTeX body content for the user's requested PDF document. "
            "Do NOT include the preamble (\\documentclass, \\begin{document}, etc.), as this will be inserted automatically into a pre-existing template. "
            "Just output the raw LaTeX code for the document's body. Do not enclose the output in markdown code blocks.\n\n"
            f"Latest request: {prepared_prompt.original_prompt}"
        )
        
        try:
            draft = await self._llm_manager.chat(
                drafting_prompt,
                system_prompt="You are an expert LaTeX developer. Output ONLY valid, raw LaTeX code without any markdown formatting, preambles, or explanations.",
                history=history,
                model_name="deepseek-r1:8b",
            )
        except Exception as exc:
            raise GenerationError(f"DeepSeek LaTeX drafting failed: {exc}") from exc
            
        if not getattr(draft, "success", False) or not str(getattr(draft, "content", "")).strip():
            raise GenerationError(f"DeepSeek LaTeX drafting failed: {getattr(draft, 'error', 'empty draft')}")
            
        # Strip potential markdown blocks if the model ignored instructions
        content = str(draft.content).strip()
        if content.startswith("```latex"):
            content = content[8:]
        elif content.startswith("```"):
            content = content[3:]
        if content.endswith("```"):
            content = content[:-3]
            
        arguments["content"] = content.strip()
        return arguments, getattr(draft, "model", None)

    async def _generate_answer(
        self,
        prepared_prompt: PreparedPrompt,
        request: AgentRequest,
        request_id: str,
    ) -> Any:
        """
        Delegate direct (no-tool) answer generation to `LLMManager`.

        Args:
            prepared_prompt: Output of `_prepare_prompt()`.
            request: The original `AgentRequest` (used only for
                correlation/logging here; prompt content comes
                entirely from `prepared_prompt`).
            request_id: Correlation ID for logging.

        Returns:
            The LLM response object as returned by `LLMManager.chat()`
            (duck-typed via `LLMManagerProtocol`; expected to expose at
            least `.success`, `.content`, `.model`, `.error`).

        Raises:
            GenerationError: If `LLMManager` fails, or reports
                `success=False`.
        """
        self._logger.info(
            "[%s] llm generation start | session=%s", request_id, request.session_id
        )
        try:
            history = await self._get_history_if_available(request.session_id)
            result = await self._llm_manager.chat(
                prepared_prompt.user_prompt,
                system_prompt=prepared_prompt.system_prompt,
                history=history,
            )
        except Exception as exc:  # noqa: BLE001
            self._logger.error("[%s] llm generation failed | %s", request_id, exc)
            raise GenerationError(f"LLM generation failed: {exc}") from exc

        if not getattr(result, "success", False):
            error_msg = getattr(result, "error", "unknown error")
            self._logger.error(
                "[%s] llm reported failure | %s", request_id, error_msg
            )
            raise GenerationError(f"LLM generation failed: {error_msg}")

        self._logger.info(
            "[%s] llm generation complete | model=%s",
            request_id, getattr(result, "model", "unknown"),
        )
        return result

    async def _generate_tool_answer(
        self,
        prepared_prompt: PreparedPrompt,
        tool_result: ToolResult,
        request: AgentRequest,
        request_id: str,
    ) -> Any:
        """
        Delegate final, tool-grounded answer generation to `LLMManager`.

        The tool's output is folded into the prompt sent back to the
        LLM so it can produce a final natural-language answer grounded
        in that result. The Orchestrator does not interpret or
        transform the tool output itself beyond this straightforward
        inclusion -- any smarter grounding strategy (e.g. structured
        citation) belongs in PromptEngineer, not here.

        Args:
            prepared_prompt: Output of `_prepare_prompt()`.
            tool_result: Output of `_execute_tool()`.
            request: The original `AgentRequest`.
            request_id: Correlation ID for logging.

        Returns:
            The LLM response object as returned by `LLMManager.chat()`.

        Raises:
            GenerationError: If `LLMManager` fails, or reports
                `success=False`.
        """
        self._logger.info(
            "[%s] llm tool-answer generation start | tool=%s",
            request_id, tool_result.tool_name,
        )
        grounded_prompt = (
            f"{prepared_prompt.user_prompt}\n\n"
            f"[Tool '{tool_result.tool_name}' result]\n{tool_result.output}"
        )
        try:
            history = await self._get_history_if_available(request.session_id)
            result = await self._llm_manager.chat(
                grounded_prompt,
                system_prompt=prepared_prompt.system_prompt,
                history=history,
            )
        except Exception as exc:  # noqa: BLE001
            self._logger.error(
                "[%s] llm tool-answer generation failed | %s", request_id, exc
            )
            raise GenerationError(
                f"LLM tool-grounded generation failed: {exc}"
            ) from exc

        if not getattr(result, "success", False):
            error_msg = getattr(result, "error", "unknown error")
            self._logger.error(
                "[%s] llm reported failure on tool-answer | %s",
                request_id, error_msg,
            )
            raise GenerationError(
                f"LLM tool-grounded generation failed: {error_msg}"
            )

        self._logger.info(
            "[%s] llm tool-answer generation complete | model=%s",
            request_id, getattr(result, "model", "unknown"),
        )
        return result

    # ------------------------------------------------------------------
    # Memory (optional)
    # ------------------------------------------------------------------

    async def _get_history_if_available(self, session_id: str) -> Optional[List[Any]]:
        """
        Fetch prior conversation history from `MemoryManager`, if configured.

        Args:
            session_id: The session to fetch history for.

        Returns:
            The history list from `MemoryManager`, or `None` if no
            memory is configured or if the fetch fails. A memory read
            failure is treated as "no history available" rather than
            an orchestration failure -- a turn should still be
            answerable without prior context.
        """
        if self._memory is None:
            return None
        try:
            return await self._memory.get_history(session_id)
        except Exception as exc:  # noqa: BLE001
            self._logger.warning(
                "Failed to fetch memory history for session=%s | %s",
                session_id, exc,
            )
            return None

    async def _persist_to_memory(
        self,
        request: AgentRequest,
        response: AgentResponse,
        request_id: str,
    ) -> None:
        """
        Persist the completed turn to `MemoryManager`, if configured.

        Args:
            request: The original `AgentRequest`.
            response: The final `AgentResponse` for this turn.
            request_id: Correlation ID for logging.

        Returns:
            None. Persistence failures are logged, not raised -- an
            otherwise-successful turn should not be reported as failed
            just because writing it to memory afterward didn't work.
        """
        if self._memory is None:
            return
        try:
            await self._memory.append_turn(
                request.session_id,
                user_message=request.message,
                assistant_message=response.message,
            )
        except Exception as exc:  # noqa: BLE001
            self._logger.warning(
                "[%s] failed to persist turn to memory | %s", request_id, exc
            )

    # ------------------------------------------------------------------
    # Logging Helpers
    # ------------------------------------------------------------------

    def _log_request(self, request: AgentRequest, request_id: str) -> None:
        """
        Log an incoming request.

        Args:
            request: The `AgentRequest` being processed.
            request_id: Correlation ID for this turn.

        Returns:
            None.
        """
        self._logger.info(
            "[%s] request received | user=%s | session=%s | stream=%s | message_len=%d",
            request_id, request.user_id, request.session_id,
            request.stream, len(request.message),
        )

    def _log_response(self, response: AgentResponse, request_id: str) -> None:
        """
        Log a final (or failed) response.

        Args:
            response: The `AgentResponse` being returned to the caller.
            request_id: Correlation ID for this turn.

        Returns:
            None.
        """
        if response.success:
            self._logger.info(
                "[%s] response ready | model=%s | tool_used=%s | latency=%.3fs",
                request_id, response.model, response.tool_used, response.latency,
            )
        else:
            self._logger.error(
                "[%s] response failed | latency=%.3fs | error=%s",
                request_id, response.latency, response.error,
            )

    # ------------------------------------------------------------------
    # Timing Helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _start_timer() -> float:
        """Return a monotonic start timestamp for latency measurement."""
        return time.monotonic()

    def _measure_latency(self, start_time: float) -> float:
        """
        Compute elapsed wall-clock seconds since `start_time`.

        Args:
            start_time: A timestamp previously obtained from `_start_timer()`.

        Returns:
            Elapsed seconds as a float.
        """
        return time.monotonic() - start_time

    # ------------------------------------------------------------------
    # Health Check
    # ------------------------------------------------------------------

    async def health_check(self) -> Dict[str, bool]:
        """
        Check the reachability/health of every configured collaborator.

        Optional collaborators (`memory`, `mcp_client`) are reported as
        `True` when not configured -- their absence is a valid
        configuration, not an unhealthy state. When configured, their
        actual `health_check()` result is used.

        Returns:
            A dict with keys "llm", "planner", "prompt_engineer", "mcp"
            (and "memory" when configured), each mapping to a bool.
            Never raises -- every collaborator's health check is
            individually guarded so one unreachable dependency doesn't
            prevent reporting on the others.
        """
        results: Dict[str, bool] = {
            "llm": await self._safe_health_check(self._llm_manager),
            "planner": await self._safe_health_check(self._planner),
            "prompt_engineer": await self._safe_health_check(self._prompt_engineer),
            "mcp": (
                True
                if self._mcp_client is None
                else await self._safe_health_check(self._mcp_client)
            ),
        }
        if self._memory is not None:
            results["memory"] = await self._safe_health_check(self._memory)

        self._logger.info("Health check | %s", results)
        return results

    @staticmethod
    async def _safe_health_check(collaborator: Any) -> bool:
        """
        Call `collaborator.health_check()` and never raise.

        Args:
            collaborator: Any object exposing an async `health_check()`.

        Returns:
            The collaborator's reported health, or `False` if the call
            itself raised (an unreachable dependency is unhealthy, not
            a reason to crash the health check itself).
        """
        try:
            return bool(await collaborator.health_check())
        except Exception:  # noqa: BLE001
            return False


# ============================================================================
# Usage Example
# ============================================================================
#
# Illustrative only -- not executed on import. Assumes `llm_manager`,
# `planner`, and `prompt_engineer` instances already exist and satisfy
# their respective Protocols above (constructed by the application's
# composition root, not by this module).
#
# async def _example() -> None:
#     orchestrator = Orchestrator(
#         llm_manager=llm_manager,
#         planner=planner,
#         prompt_engineer=prompt_engineer,
#         memory=None,        # optional; omit or pass a MemoryManager
#         mcp_client=None,    # optional; omit or pass an MCPClient
#     )
#
#     request = AgentRequest(
#         message="What's the weather in Marrakesh right now?",
#         user_id="user_123",
#         session_id="session_abc",
#     )
#
#     response = await orchestrator.process(request)
#
#     if response.success:
#         print(response.message)
#     else:
#         print(f"Orchestration failed: {response.error}")
#
#     status = await orchestrator.health_check()
#     print(status)
