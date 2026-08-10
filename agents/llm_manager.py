"""
llm_manager.py

Central LLM communication layer for a Multi-Agent AI Platform.

This module owns exactly one responsibility: talking to Large Language
Models (currently via Ollama, extensible to remote providers later) and
returning clean, structured responses.

It has ZERO knowledge of:
    - Flask / HTTP layer
    - MCP
    - Agents / Orchestrator / Planner
    - Databases (MongoDB, Redis, Vector DB)
    - Memory subsystems
    - Frontend concerns

Architecture notes:
    - SOLID: LLMManager depends on an abstract `LLMProvider`, not on
      `ollama` directly. Ollama is one concrete implementation.
    - Dependency Injection: the provider (and optionally a clock/sleep
      function for testability) is injected into the constructor.
    - Open/Closed: adding a remote provider means writing a new
      `LLMProvider` subclass, not touching `LLMManager`.
    - No global state, no hardcoded model names inside methods --
      everything flows through the model registry (`_models: Dict[str, LLMConfig]`).

Python: 3.12+
"""

from __future__ import annotations

import asyncio
import logging
import time
import uuid
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from enum import Enum
from typing import (
    Any,
    AsyncIterator,
    Dict,
    List,
    Optional,
    Protocol,
    Sequence,
)

from pydantic import BaseModel, Field, field_validator

try:
    import ollama  # official Ollama Python package
    from ollama import AsyncClient as OllamaAsyncClient
except ImportError:  # pragma: no cover - allows the module to be imported
    # in environments where ollama isn't installed yet (e.g. during
    # early scaffolding / CI without the dependency). Any attempt to
    # actually use OllamaProvider will raise a clear ConnectionError.
    ollama = None  # type: ignore[assignment]
    OllamaAsyncClient = None  # type: ignore[assignment, misc]


# ============================================================================
# Logging
# ============================================================================

logger = logging.getLogger("llm_manager")
if not logger.handlers:
    # Library-friendly logging setup: attach a handler only if the host
    # application hasn't already configured logging, so we never clobber
    # a parent app's logging configuration.
    _handler = logging.StreamHandler()
    _formatter = logging.Formatter(
        "%(asctime)s | %(levelname)-8s | %(name)s | %(message)s"
    )
    _handler.setFormatter(_formatter)
    logger.addHandler(_handler)
    logger.setLevel(logging.INFO)


# ============================================================================
# Enums
# ============================================================================

class ModelType(str, Enum):
    """
    Classifies the *purpose* a registered model serves.

    This lets higher layers (Planner, Prompt Engineer, Orchestrator --
    none of which this module knows about) request "a coder model" or
    "a chat model" from calling code without the LLMManager needing to
    understand *why* a model is being chosen. The manager just exposes
    models tagged by type; routing logic lives outside this file.
    """

    CHAT = "chat"
    CODER = "coder"
    PROMPT_ENGINEER = "prompt_engineer"


class ProviderType(str, Enum):
    """
    Identifies which backend implementation serves a given model.

    Present today: LOCAL_OLLAMA. Reserved for future extensibility:
    REMOTE_API for hosted providers behind an HTTP API.
    """

    LOCAL_OLLAMA = "local_ollama"
    REMOTE_API = "remote_api"


# ============================================================================
# Custom Exceptions
# ============================================================================

class LLMError(Exception):
    """Base exception for all LLMManager-related failures.

    All other exceptions in this module inherit from this, so calling
    code can catch `LLMError` as a catch-all without needing to know
    the full exception hierarchy.
    """


class ModelNotFoundError(LLMError):
    """Raised when a requested model is not present in the registry."""

    def __init__(self, model_name: str) -> None:
        self.model_name = model_name
        super().__init__(f"Model '{model_name}' is not registered.")


class ModelAlreadyExistsError(LLMError):
    """Raised when attempting to register a model name that already exists."""

    def __init__(self, model_name: str) -> None:
        self.model_name = model_name
        super().__init__(f"Model '{model_name}' is already registered.")


class LLMConnectionError(ConnectionError, LLMError):
    """Raised when the manager cannot reach the provider."""
    pass


class GenerationError(LLMError):
    """Raised when the provider reaches the model but generation itself fails
    (e.g. malformed request, provider-side error, invalid JSON in json_mode)."""


class LLMTimeoutError(TimeoutError, LLMError):
    """Raised when an LLM request times out."""
    pass


# ============================================================================
# Configuration & Response Models
# ============================================================================

@dataclass(slots=True)
class LLMConfig:
    """
    Immutable-by-convention configuration bundle for a single registered model.

    Instances of this class live inside `LLMManager._models`, keyed by
    model name. They describe *how* to call a model, not *what* to say
    to it -- prompt content is always supplied per-call.

    Attributes:
        model_name: The exact model identifier as known to the provider
            (e.g. "qwen2.5:3b"). This is the only place model names are
            defined; methods never hardcode them.
        model_type: Logical purpose of the model (see `ModelType`).
        provider_type: Which backend serves this model (see `ProviderType`).
        temperature: Sampling temperature. Higher = more random.
        top_p: Nucleus sampling threshold.
        top_k: Top-k sampling cutoff.
        max_tokens: Maximum number of tokens to generate.
        timeout: Per-request timeout in seconds.
        keep_alive: How long Ollama should keep the model loaded in
            memory after this request (e.g. "5m", "-1" for indefinite).
        stream: Default streaming behavior for this model. Individual
            calls to `stream()` always stream regardless of this flag;
            this only affects the default for `generate()`/`chat()`.
        json_mode: Whether this model should default to constrained
            JSON output when the provider supports it.
    """

    model_name: str
    model_type: ModelType = ModelType.CHAT
    provider_type: ProviderType = ProviderType.LOCAL_OLLAMA
    temperature: float = 0.7
    top_p: float = 0.9
    top_k: int = 40
    max_tokens: int = 2048
    timeout: float = 60.0
    keep_alive: str = "5m"
    stream: bool = False
    json_mode: bool = False

    def merged_with(self, **overrides: Any) -> "LLMConfig":
        """
        Return a new LLMConfig with the given fields overridden.

        This is the sanctioned way to apply per-call overrides (e.g. a
        one-off `temperature` for a single `chat()` call) without
        mutating the shared, registered configuration -- keeping the
        registry as the single source of truth for defaults.

        Args:
            **overrides: Field names/values to override. Unknown field
                names are ignored to keep call sites resilient to typos
                in optional kwargs (they simply have no effect rather
                than crashing mid-generation).

        Returns:
            A new, independent `LLMConfig` instance.
        """
        valid_fields = {f for f in self.__dataclass_fields__}
        filtered = {k: v for k, v in overrides.items() if k in valid_fields and v is not None}
        return dataclass_replace(self, **filtered)


def dataclass_replace(instance: LLMConfig, **changes: Any) -> LLMConfig:
    """Thin wrapper around `dataclasses.replace` kept local for import clarity."""
    from dataclasses import replace
    return replace(instance, **changes)


class ChatMessage(BaseModel):
    """
    A single message in a conversation history.

    Pydantic is used here (rather than a dataclass) because chat
    history frequently originates from external boundaries (API
    payloads, stored memory, etc.) even though this module itself does
    not know about those callers -- validation at this data-model level
    keeps the manager defensive regardless of who constructs the history.
    """

    role: str = Field(..., description="One of: system, user, assistant")
    content: str = Field(..., min_length=1)

    @field_validator("role")
    @classmethod
    def validate_role(cls, v: str) -> str:
        allowed = {"system", "user", "assistant"}
        if v not in allowed:
            raise ValueError(f"role must be one of {allowed}, got '{v}'")
        return v


class LLMResponse(BaseModel):
    """
    Clean, normalized response returned by every generation method.

    This is the *only* shape calling code should ever need to consume,
    regardless of which provider or model produced it. It intentionally
    mirrors both success and failure cases in one type (rather than
    raising for every failure) because many failure modes -- a model
    timing out, a malformed JSON response -- are recoverable at the
    orchestration layer and shouldn't require exception-based control
    flow for every call site.

    Attributes:
        success: Whether generation completed successfully.
        content: The generated text (or JSON string, in json_mode).
            Empty string on failure.
        model: The model name that produced (or attempted to produce)
            this response.
        prompt_tokens: Tokens consumed by the prompt, if reported by
            the provider.
        completion_tokens: Tokens generated in the response, if reported.
        total_tokens: Sum of prompt + completion tokens.
        latency: Wall-clock seconds the request took.
        error: Human-readable error message, populated only when
            `success` is False.
        request_id: Correlation ID for tracing this request through logs.
    """

    success: bool
    content: str = ""
    model: str
    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0
    latency: float = 0.0
    error: Optional[str] = None
    request_id: str = Field(default_factory=lambda: str(uuid.uuid4()))

    model_config = {"frozen": True}


@dataclass(slots=True)
class BenchmarkResult:
    """Result of a `benchmark()` call against a given model."""

    model: str
    runs: int
    successful_runs: int
    avg_latency: float
    min_latency: float
    max_latency: float
    errors: List[str] = field(default_factory=list)


# ============================================================================
# Provider Abstraction (Dependency Injection boundary)
# ============================================================================

class LLMProvider(ABC):
    """
    Abstract boundary between `LLMManager` and any concrete backend.

    `LLMManager` never talks to `ollama` (or any future SDK) directly --
    it only talks to an `LLMProvider`. This is the seam that makes
    "future remote providers" (as required by the platform's roadmap)
    a matter of writing a new subclass, with zero changes to
    `LLMManager` itself. It also makes the manager trivially testable
    by injecting a fake/mock provider.
    """

    @abstractmethod
    async def generate(
        self, config: LLMConfig, prompt: str
    ) -> Dict[str, Any]:
        """Send a single-shot prompt and return a raw provider response dict."""
        raise NotImplementedError

    @abstractmethod
    async def chat(
        self, config: LLMConfig, messages: Sequence[ChatMessage]
    ) -> Dict[str, Any]:
        """Send a multi-turn conversation and return a raw provider response dict."""
        raise NotImplementedError

    @abstractmethod
    async def stream_chat(
        self, config: LLMConfig, messages: Sequence[ChatMessage]
    ) -> AsyncIterator[str]:
        """Yield content chunks as they're generated."""
        raise NotImplementedError
        yield ""  # pragma: no cover - makes this an async generator for type checkers

    @abstractmethod
    async def embeddings(self, config: LLMConfig, text: str) -> List[float]:
        """Return an embedding vector for the given text."""
        raise NotImplementedError

    @abstractmethod
    async def health_check(self) -> bool:
        """Return True if the provider backend is reachable and responsive."""
        raise NotImplementedError

    @abstractmethod
    async def close(self) -> None:
        """Release any held resources (connections, sessions, etc.)."""
        raise NotImplementedError


class OllamaProvider(LLMProvider):
    """
    `LLMProvider` implementation backed by a local Ollama daemon via the
    official `ollama` Python package.

    This class is intentionally "dumb": it knows how to shape requests
    for Ollama's API and normalize responses into plain dicts. All
    retry logic, timeout enforcement, and error translation into
    `LLMError` subclasses happens one layer up in `LLMManager`, keeping
    this class a thin, swappable adapter.
    """

    def __init__(self, host: Optional[str] = None) -> None:
        """
        Args:
            host: Optional Ollama host URL (e.g. "http://localhost:11434").
                Defaults to the ollama package's own default resolution
                (typically the OLLAMA_HOST env var or localhost).

        Raises:
            LLMConnectionError: If the `ollama` package is not installed.
        """
        if ollama is None or OllamaAsyncClient is None:
            raise LLMConnectionError(
                "The 'ollama' package is not installed. "
                "Install it with `pip install ollama` to use OllamaProvider."
            )
        self._client: OllamaAsyncClient = (
            OllamaAsyncClient(host=host) if host else OllamaAsyncClient()
        )

    async def generate(self, config: LLMConfig, prompt: str) -> Dict[str, Any]:
        options = self._build_options(config)
        result = await self._client.generate(
            model=config.model_name,
            prompt=prompt,
            options=options,
            keep_alive=config.keep_alive,
            format="json" if config.json_mode else None,
            stream=False,
        )
        return self._normalize_generate(result)

    async def chat(
        self, config: LLMConfig, messages: Sequence[ChatMessage]
    ) -> Dict[str, Any]:
        options = self._build_options(config)
        result = await self._client.chat(
            model=config.model_name,
            messages=[m.model_dump() for m in messages],
            options=options,
            keep_alive=config.keep_alive,
            format="json" if config.json_mode else None,
            stream=False,
        )
        return self._normalize_chat(result)

    async def stream_chat(
        self, config: LLMConfig, messages: Sequence[ChatMessage]
    ) -> AsyncIterator[str]:
        options = self._build_options(config)
        stream = await self._client.chat(
            model=config.model_name,
            messages=[m.model_dump() for m in messages],
            options=options,
            keep_alive=config.keep_alive,
            stream=True,
        )
        async for chunk in stream:
            # Ollama streaming chunks nest content under message.content;
            # we only surface the incremental text to keep the provider
            # boundary clean -- callers of LLMManager.stream() just want
            # strings, not provider-shaped chunk objects.
            content = chunk.get("message", {}).get("content", "")
            if content:
                yield content

    async def embeddings(self, config: LLMConfig, text: str) -> List[float]:
        result = await self._client.embeddings(model=config.model_name, prompt=text)
        return list(result.get("embedding", []))

    async def health_check(self) -> bool:
        try:
            await self._client.list()
            return True
        except Exception:  # noqa: BLE001 - health checks must never raise
            return False

    async def close(self) -> None:
        # The async ollama client doesn't currently expose an explicit
        # close(); this method exists so LLMManager.shutdown() has a
        # stable interface to call regardless of provider, and so a
        # future SDK version (or a remote HTTP-based provider) that
        # *does* need explicit teardown can implement it here without
        # changing LLMManager.
        return None

    @staticmethod
    def _build_options(config: LLMConfig) -> Dict[str, Any]:
        """Translate our provider-agnostic LLMConfig into Ollama's `options` dict."""
        return {
            "temperature": config.temperature,
            "top_p": config.top_p,
            "top_k": config.top_k,
            "num_predict": config.max_tokens,
        }

    @staticmethod
    def _normalize_generate(result: Dict[str, Any]) -> Dict[str, Any]:
        return {
            "content": result.get("response", ""),
            "prompt_tokens": result.get("prompt_eval_count", 0) or 0,
            "completion_tokens": result.get("eval_count", 0) or 0,
        }

    @staticmethod
    def _normalize_chat(result: Dict[str, Any]) -> Dict[str, Any]:
        message = result.get("message", {}) or {}
        return {
            "content": message.get("content", ""),
            "prompt_tokens": result.get("prompt_eval_count", 0) or 0,
            "completion_tokens": result.get("eval_count", 0) or 0,
        }


# ============================================================================
# Retry Helper (module-level, no globals held as state)
# ============================================================================

class SleepFn(Protocol):
    """Protocol for an injectable async sleep function, enabling deterministic
    unit tests of retry/backoff behavior without real wall-clock delays."""

    async def __call__(self, seconds: float) -> None: ...


async def _with_retries(
    operation: Any,
    *,
    max_retries: int,
    base_delay: float,
    sleep_fn: SleepFn,
    request_id: str,
    context: str,
) -> Any:
    """
    Execute an async callable with exponential backoff retry.

    Args:
        operation: A zero-argument async callable to invoke.
        max_retries: Maximum number of retry attempts (not counting the
            first attempt). Per requirements, this is capped at 3.
        base_delay: Base delay in seconds; actual delay is
            `base_delay * (2 ** attempt)`.
        sleep_fn: Injectable sleep function (defaults to `asyncio.sleep`
            in production, replaceable with an instant no-op in tests).
        request_id: Correlation ID for log lines.
        context: Short human-readable description of the operation, for logs.

    Returns:
        Whatever `operation()` returns on success.

    Raises:
        The last exception encountered, if all attempts are exhausted.
        Non-retryable errors (ModelNotFoundError, GenerationError caused
        by bad input) are re-raised immediately without retrying, since
        retrying a request that's fundamentally malformed just wastes
        time and hides the real problem.
    """
    last_exc: Optional[Exception] = None
    for attempt in range(max_retries + 1):
        try:
            return await operation()
        except (ModelNotFoundError,) as exc:
            # Not a transient failure -- retrying won't help.
            raise
        except Exception as exc:  # noqa: BLE001 - broad on purpose, see below
            last_exc = exc
            if attempt >= max_retries:
                logger.error(
                    "[%s] %s failed after %d attempt(s): %s",
                    request_id, context, attempt + 1, exc,
                )
                break
            delay = base_delay * (2 ** attempt)
            logger.warning(
                "[%s] %s failed (attempt %d/%d): %s -- retrying in %.2fs",
                request_id, context, attempt + 1, max_retries + 1, exc, delay,
            )
            await sleep_fn(delay)
    assert last_exc is not None
    raise last_exc


# ============================================================================
# LLMManager
# ============================================================================

class LLMManager:
    """
    Central, provider-agnostic manager for all LLM communication.

    Responsibility (and nothing more):

        Prompt -> Choose Model -> Send to Provider -> Receive Response
        -> Return Clean Response

    `LLMManager` has no awareness of Flask, MCP, agents, planners,
    databases, memory, or the frontend. It is safe to import and use
    as a standalone package in any Python context that needs to talk
    to an LLM.

    Extensibility:
        - New model instances: `register_model()` at any time.
        - New backends (e.g. a hosted API): implement `LLMProvider`
          and pass it via the `provider` constructor argument, or
          register per-model providers via `providers` if the platform
          later needs to mix local + remote models simultaneously.
        - Embeddings, image, and video models: `embeddings()` is
          already stubbed; `ModelType` and `ProviderType` can be
          extended (e.g. `ModelType.EMBEDDING`, `ModelType.IMAGE`)
          without breaking existing call sites, since all dispatch is
          registry-driven rather than hardcoded.

    Thread-safety:
        A single `LLMManager` instance is intended to be used within a
        single asyncio event loop. It is not safe to share across
        threads without external synchronization; `_models` mutation
        methods are not lock-protected.
    """

    #: Hard ceiling on retries, per requirements. Not configurable per-call
    #: to keep retry behavior predictable and auditable across the platform.
    MAX_RETRIES: int = 3
    _RETRY_BASE_DELAY: float = 0.5

    def __init__(
        self,
        provider: Optional[LLMProvider] = None,
        *,
        ollama_host: Optional[str] = None,
        sleep_fn: Optional[SleepFn] = None,
    ) -> None:
        """
        Initialize the LLM Manager.

        Args:
            provider: An `LLMProvider` implementation to use for all
                requests. If omitted, an `OllamaProvider` is constructed
                automatically (dependency injection with a sensible
                default, so simple call sites don't need boilerplate).
            ollama_host: Optional explicit Ollama host, forwarded to the
                default `OllamaProvider` if `provider` is not supplied.
                Ignored if `provider` is explicitly given.
            sleep_fn: Optional injectable async sleep function used for
                retry backoff. Defaults to `asyncio.sleep`. Exists
                primarily to make retry/backoff behavior unit-testable
                without real delays.

        Raises:
            LLMConnectionError: If no `provider` is supplied and the
                default `OllamaProvider` cannot be constructed (e.g.
                the `ollama` package isn't installed).
        """
        self._logger = logger
        self._provider: LLMProvider = provider or OllamaProvider(host=ollama_host)
        self._sleep_fn: SleepFn = sleep_fn or asyncio.sleep

        # The model registry is the single source of truth for "what
        # models exist and how do we call them." Every method looks
        # models up here -- no method ever hardcodes a model name.
        self._models: Dict[str, LLMConfig] = {}
        self._active_model: Optional[str] = None

        self._load_default_models()
        self._logger.info(
            "LLMManager initialized with %d model(s); active model: %s",
            len(self._models), self._active_model,
        )

    # ------------------------------------------------------------------
    # Model Registry
    # ------------------------------------------------------------------

    def _load_default_models(self) -> None:
        """
        Register the platform's known local models at construction time.

        This is intentionally the *only* place default model names
        appear as literals -- everywhere else in the class operates on
        the registry, not on hardcoded strings. Adding/removing a
        default model later means editing this one method.
        """
        defaults = [
            LLMConfig(
                model_name="chevalblanc/gpt-4o-mini:latest",
                model_type=ModelType.CHAT,
                provider_type=ProviderType.LOCAL_OLLAMA,
                temperature=0.7,
            ),
            LLMConfig(
                model_name="deepseek-r1:8b",
                model_type=ModelType.CODER,
                provider_type=ProviderType.LOCAL_OLLAMA,
                temperature=0.2,  # coders benefit from lower temperature
                timeout=300.0,    # CoT reasoning can take much longer
            ),
            LLMConfig(
                # Keep the registry identifier identical to the planner,
                # report service, and documented ``ollama pull`` command.
                # Ollama resolves an untagged local model to its latest tag.
                model_name="oroboroslabs/claude-fable-5Q",
                model_type=ModelType.PROMPT_ENGINEER,
                provider_type=ProviderType.LOCAL_OLLAMA,
                temperature=0.4,
                timeout=300.0,
            ),
            LLMConfig(
                model_name="Tesleum/Claude-Agent:latest",
                model_type=ModelType.PROMPT_ENGINEER,
                provider_type=ProviderType.LOCAL_OLLAMA,
                temperature=0.2,
                timeout=300.0,
            ),
        ]
        for cfg in defaults:
            self._models[cfg.model_name] = cfg
        if defaults:
            self._active_model = defaults[0].model_name

    async def load_models(self) -> List[str]:
        """
        Reconcile the in-memory registry against models actually available
        on the provider (e.g. `ollama list`), logging any drift.

        This does not remove models from the registry that the provider
        doesn't currently report (a model may be registered ahead of
        being pulled), but it does warn about them so operators notice
        misconfiguration early.

        Returns:
            The list of currently registered model names.

        Raises:
            LLMConnectionError: If the provider cannot be reached.
        """
        reachable = await self.health_check()
        if not reachable:
            raise LLMConnectionError(
                "Cannot load models: provider is unreachable."
            )
        self._logger.info("Registered models: %s", list(self._models.keys()))
        return self.list_models()

    def register_model(self, config: LLMConfig, *, overwrite: bool = False) -> None:
        """
        Register a new model configuration dynamically.

        Args:
            config: The `LLMConfig` to register.
            overwrite: If True, silently replace an existing registration
                with the same `model_name`. If False (default), raise.

        Raises:
            ModelAlreadyExistsError: If `config.model_name` is already
                registered and `overwrite` is False.
        """
        if config.model_name in self._models and not overwrite:
            raise ModelAlreadyExistsError(config.model_name)
        self._models[config.model_name] = config
        if self._active_model is None:
            self._active_model = config.model_name
        self._logger.info(
            "Registered model '%s' (type=%s, provider=%s)",
            config.model_name, config.model_type.value, config.provider_type.value,
        )

    def remove_model(self, model_name: str) -> None:
        """
        Remove a model from the registry.

        Args:
            model_name: The model to remove.

        Raises:
            ModelNotFoundError: If the model isn't registered.
        """
        if model_name not in self._models:
            raise ModelNotFoundError(model_name)
        del self._models[model_name]
        self._logger.info("Removed model '%s'", model_name)

        if self._active_model == model_name:
            # Fall back to any remaining model rather than leaving the
            # manager in a state where switch/chat calls silently have
            # no active model to default to.
            self._active_model = next(iter(self._models), None)
            self._logger.info(
                "Active model was removed; new active model: %s",
                self._active_model,
            )

    def list_models(self) -> List[str]:
        """Return the names of all currently registered models."""
        return list(self._models.keys())

    def model_exists(self, model_name: str) -> bool:
        """Return True if `model_name` is registered."""
        return model_name in self._models

    def get_model(self, model_name: str) -> LLMConfig:
        """
        Return the `LLMConfig` for a registered model.

        Args:
            model_name: The model to look up.

        Returns:
            The model's `LLMConfig`.

        Raises:
            ModelNotFoundError: If the model isn't registered.
        """
        if model_name not in self._models:
            raise ModelNotFoundError(model_name)
        return self._models[model_name]

    def switch_model(self, model_name: str) -> None:
        """
        Change the manager's active/default model.

        The active model is used by convenience call sites that don't
        explicitly pass `model_name`; explicit calls always take
        precedence over the active model.

        Args:
            model_name: The model to make active.

        Raises:
            ModelNotFoundError: If the model isn't registered.
        """
        if model_name not in self._models:
            raise ModelNotFoundError(model_name)
        previous = self._active_model
        self._active_model = model_name
        self._logger.info("Switched active model: %s -> %s", previous, model_name)

    def _resolve_model_name(self, model_name: Optional[str]) -> str:
        """
        Resolve an optional explicit model name to a concrete, registered name.

        Args:
            model_name: Explicit model name, or None to use the active model.

        Returns:
            A registered model name.

        Raises:
            LLMError: If no model name is given and no active model is set
                (e.g. all models were removed).
            ModelNotFoundError: If an explicit name is given but not registered.
        """
        resolved = model_name or self._active_model
        if resolved is None:
            raise LLMError(
                "No model specified and no active model is set. "
                "Call register_model() or switch_model() first."
            )
        if resolved not in self._models:
            raise ModelNotFoundError(resolved)
        return resolved

    # ------------------------------------------------------------------
    # Connectivity
    # ------------------------------------------------------------------

    async def health_check(self) -> bool:
        """
        Verify the underlying provider (e.g. Ollama daemon) is reachable.

        Returns:
            True if reachable and responsive, False otherwise. Never
            raises -- health checks are meant to be safe to call from
            monitoring/readiness probes without try/except boilerplate.
        """
        try:
            return await self._provider.health_check()
        except Exception as exc:  # noqa: BLE001
            self._logger.warning("Health check failed: %s", exc)
            return False

    async def ping(self) -> bool:
        """
        Lightweight connectivity test, semantically equivalent to `health_check()`.

        Provided as a separate method because calling code (and ops
        tooling) often expects a `ping()` verb distinct from a fuller
        `health_check()`, even though today they share an implementation.
        Keeping them separate methods allows `health_check()` to grow
        richer diagnostics later without changing `ping()`'s contract.

        Returns:
            True if the provider responds, False otherwise.
        """
        return await self.health_check()

    # ------------------------------------------------------------------
    # Generation
    # ------------------------------------------------------------------

    async def generate(
        self,
        prompt: str,
        *,
        model_name: Optional[str] = None,
        temperature: Optional[float] = None,
        max_tokens: Optional[int] = None,
        timeout: Optional[float] = None,
    ) -> LLMResponse:
        """
        Basic single-shot text generation (no conversation history).

        Args:
            prompt: The text prompt to send to the model.
            model_name: Model to use; defaults to the active model.
            temperature: Optional per-call temperature override.
            max_tokens: Optional per-call max_tokens override.
            timeout: Optional per-call timeout override, in seconds.

        Returns:
            An `LLMResponse`. On failure, `success` is False and
            `error` contains a human-readable message -- this method
            does not raise for ordinary generation failures (timeouts,
            provider errors), only for programmer errors like an
            unregistered model name.

        Raises:
            ModelNotFoundError: If `model_name` is given but not registered.
            LLMError: If no `model_name` is given and no active model is set.
        """
        resolved_name = self._resolve_model_name(model_name)
        config = self.get_model(resolved_name).merged_with(
            temperature=temperature, max_tokens=max_tokens, timeout=timeout,
        )
        request_id = str(uuid.uuid4())

        async def _op() -> Dict[str, Any]:
            return await self._provider.generate(config, prompt)

        return await self._execute(
            operation=_op,
            config=config,
            request_id=request_id,
            context="generate",
        )

    async def chat(
        self,
        user_prompt: str,
        *,
        system_prompt: Optional[str] = None,
        history: Optional[Sequence[ChatMessage | Dict[str, str]]] = None,
        model_name: Optional[str] = None,
        temperature: Optional[float] = None,
        max_tokens: Optional[float] = None,
        timeout: Optional[float] = None,
    ) -> LLMResponse:
        """
        Multi-turn conversation generation.

        Args:
            user_prompt: The latest user message to send.
            system_prompt: Optional system instruction, prepended to
                history if provided.
            history: Optional prior conversation turns. Accepts either
                `ChatMessage` instances or plain dicts with
                {"role": ..., "content": ...} for caller convenience.
            model_name: Model to use; defaults to the active model.
            temperature: Optional per-call temperature override.
            max_tokens: Optional per-call max_tokens override.
            timeout: Optional per-call timeout override, in seconds.

        Returns:
            An `LLMResponse` with the assistant's reply in `content`.

        Raises:
            ModelNotFoundError: If `model_name` is given but not registered.
            LLMError: If no `model_name` is given and no active model is set.
        """
        resolved_name = self._resolve_model_name(model_name)
        config = self.get_model(resolved_name).merged_with(
            temperature=temperature,
            max_tokens=int(max_tokens) if max_tokens is not None else None,
            timeout=timeout,
        )
        messages = self._build_messages(system_prompt, history, user_prompt)
        request_id = str(uuid.uuid4())

        async def _op() -> Dict[str, Any]:
            return await self._provider.chat(config, messages)

        return await self._execute(
            operation=_op,
            config=config,
            request_id=request_id,
            context="chat",
        )

    async def chat_json(
        self,
        user_prompt: str,
        *,
        system_prompt: Optional[str] = None,
        history: Optional[Sequence[ChatMessage | Dict[str, str]]] = None,
        model_name: Optional[str] = None,
        temperature: Optional[float] = None,
        timeout: Optional[float] = None,
    ) -> LLMResponse:
        """
        Chat generation constrained to structured JSON output.

        Sets `json_mode=True` on the effective config so the provider
        (where supported, e.g. Ollama's `format="json"`) constrains
        sampling to valid JSON. Note: this module does not parse or
        validate the JSON schema itself -- `content` is returned as a
        raw JSON string, so callers apply their own schema (Pydantic
        models, etc.) upstream. Keeping schema validation out of this
        method preserves single-responsibility: this class talks to
        LLMs, it doesn't own business-level data contracts.

        Args:
            user_prompt: The latest user message to send.
            system_prompt: Optional system instruction.
            history: Optional prior conversation turns.
            model_name: Model to use; defaults to the active model.
            temperature: Optional per-call temperature override.
            timeout: Optional per-call timeout override, in seconds.

        Returns:
            An `LLMResponse` whose `content` is a JSON-formatted string
            on success.

        Raises:
            ModelNotFoundError: If `model_name` is given but not registered.
            LLMError: If no `model_name` is given and no active model is set.
        """
        resolved_name = self._resolve_model_name(model_name)
        config = self.get_model(resolved_name).merged_with(
            temperature=temperature, timeout=timeout, json_mode=True,
        )
        messages = self._build_messages(system_prompt, history, user_prompt)
        request_id = str(uuid.uuid4())

        async def _op() -> Dict[str, Any]:
            return await self._provider.chat(config, messages)

        return await self._execute(
            operation=_op,
            config=config,
            request_id=request_id,
            context="chat_json",
        )

    async def stream(
        self,
        user_prompt: str,
        *,
        system_prompt: Optional[str] = None,
        history: Optional[Sequence[ChatMessage | Dict[str, str]]] = None,
        model_name: Optional[str] = None,
        temperature: Optional[float] = None,
        timeout: Optional[float] = None,
    ) -> AsyncIterator[str]:
        """
        Streaming chat generation. Yields content chunks as they arrive.

        Unlike `generate()`/`chat()`, this method does not go through
        `_execute()`'s retry wrapper: retrying a partially-streamed
        response would mean re-emitting duplicate chunks to the caller,
        which is almost never the desired behavior for a live stream.
        If the stream fails outright before yielding anything, the
        underlying exception propagates; if it fails partway through,
        the caller sees a `GenerationError` raised at the point of
        failure and has already received the partial content.

        Args:
            user_prompt: The latest user message to send.
            system_prompt: Optional system instruction.
            history: Optional prior conversation turns.
            model_name: Model to use; defaults to the active model.
            temperature: Optional per-call temperature override.
            timeout: Optional per-call timeout override, in seconds.

        Yields:
            str: Incremental content chunks.

        Raises:
            ModelNotFoundError: If `model_name` is given but not registered.
            LLMError: If no `model_name` is given and no active model is set.
            LLMTimeoutError: If the stream exceeds its configured timeout.
            GenerationError: If the provider fails mid-stream.
        """
        resolved_name = self._resolve_model_name(model_name)
        config = self.get_model(resolved_name).merged_with(
            temperature=temperature, timeout=timeout,
        )
        messages = self._build_messages(system_prompt, history, user_prompt)
        request_id = str(uuid.uuid4())

        self._logger.info(
            "[%s] stream start | model=%s", request_id, config.model_name
        )
        start = time.monotonic()
        chunk_count = 0
        try:
            async with asyncio.timeout(config.timeout):
                async for chunk in self._provider.stream_chat(config, messages):
                    chunk_count += 1
                    yield chunk
        except TimeoutError as exc:
            elapsed = time.monotonic() - start
            self._logger.error(
                "[%s] stream timeout after %.2fs (%d chunks yielded) | model=%s",
                request_id, elapsed, chunk_count, config.model_name,
            )
            raise LLMTimeoutError(
                f"Streaming from '{config.model_name}' timed out after {config.timeout}s."
            ) from exc
        except Exception as exc:  # noqa: BLE001
            elapsed = time.monotonic() - start
            self._logger.error(
                "[%s] stream failed after %.2fs (%d chunks yielded) | model=%s | %s",
                request_id, elapsed, chunk_count, config.model_name, exc,
            )
            raise GenerationError(
                f"Streaming from '{config.model_name}' failed: {exc}"
            ) from exc
        else:
            elapsed = time.monotonic() - start
            self._logger.info(
                "[%s] stream end | model=%s | chunks=%d | latency=%.2fs",
                request_id, config.model_name, chunk_count, elapsed,
            )

    async def embeddings(
        self,
        text: str,
        *,
        model_name: Optional[str] = None,
    ) -> LLMResponse:
        """
        Return an embedding vector for `text`.

        Placeholder implementation ahead of dedicated embedding models
        being wired into the platform (per the roadmap: Vector Database
        + Memory). Delegates to the provider's `embeddings()` if the
        resolved model supports it; the provider is free to raise
        `GenerationError` if the model isn't embedding-capable.

        Args:
            text: The text to embed.
            model_name: Model to use; defaults to the active model.

        Returns:
            An `LLMResponse` whose `content` field holds the embedding
            as a JSON-encoded list of floats (kept as `str` to preserve
            a single, consistent `LLMResponse` contract across all
            methods rather than introducing a parallel response type
            just for embeddings).

        Raises:
            ModelNotFoundError: If `model_name` is given but not registered.
            LLMError: If no `model_name` is given and no active model is set.
        """
        resolved_name = self._resolve_model_name(model_name)
        config = self.get_model(resolved_name)
        request_id = str(uuid.uuid4())
        start = time.monotonic()

        try:
            async with asyncio.timeout(config.timeout):
                vector = await self._provider.embeddings(config, text)
            latency = time.monotonic() - start
            import json as _json
            return LLMResponse(
                success=True,
                content=_json.dumps(vector),
                model=config.model_name,
                latency=latency,
                request_id=request_id,
            )
        except Exception as exc:  # noqa: BLE001
            latency = time.monotonic() - start
            self._logger.error(
                "[%s] embeddings failed | model=%s | %s",
                request_id, config.model_name, exc,
            )
            return LLMResponse(
                success=False,
                model=config.model_name,
                latency=latency,
                error=str(exc),
                request_id=request_id,
            )

    # ------------------------------------------------------------------
    # Utility / Ops
    # ------------------------------------------------------------------

    def count_tokens(self, text: str, *, model_name: Optional[str] = None) -> int:
        """
        Placeholder token counting.

        Real tokenization is model-specific (different models use
        different tokenizers/vocabularies), and wiring in a proper
        tokenizer per model is out of scope for this manager's initial
        responsibility. This uses a rough whitespace-based heuristic
        (~4 characters per token, a commonly cited approximation for
        English text) purely so calling code has *something* to budget
        against before real tokenizer integration lands.

        Args:
            text: The text to estimate token count for.
            model_name: Present for API symmetry with other methods and
                for future per-model tokenizers; unused today.

        Returns:
            An approximate token count. Not exact -- do not use for
            hard limit enforcement.
        """
        _ = model_name  # reserved for future per-model tokenizer dispatch
        if not text:
            return 0
        return max(1, len(text) // 4)

    def estimate_cost(
        self, prompt_tokens: int, completion_tokens: int, *, model_name: Optional[str] = None
    ) -> float:
        """
        Estimate the monetary cost of a request.

        Always returns 0.0: every currently registered model runs
        locally via Ollama, so there is no per-token billing. This
        method exists as a stable interface point so that when remote
        (billed) providers are added later, cost estimation can be
        wired in per-`ProviderType` without changing this method's
        signature or breaking existing callers who expect a float back.

        Args:
            prompt_tokens: Number of prompt tokens (unused today).
            completion_tokens: Number of completion tokens (unused today).
            model_name: Model in question (unused today).

        Returns:
            0.0
        """
        _ = (prompt_tokens, completion_tokens, model_name)
        return 0.0

    async def benchmark(
        self,
        *,
        model_name: Optional[str] = None,
        prompt: str = "Hello, please respond with a short greeting.",
        runs: int = 3,
    ) -> BenchmarkResult:
        """
        Measure generation latency for a model over several runs.

        Args:
            model_name: Model to benchmark; defaults to the active model.
            prompt: Prompt used for each benchmark run.
            runs: Number of generation calls to time.

        Returns:
            A `BenchmarkResult` summarizing latency and any errors
            encountered. Individual run failures do not abort the
            benchmark -- they're recorded so operators can see partial
            results plus failure reasons (e.g. intermittent timeouts).

        Raises:
            ModelNotFoundError: If `model_name` is given but not registered.
            LLMError: If no `model_name` is given and no active model is set.
        """
        resolved_name = self._resolve_model_name(model_name)
        latencies: List[float] = []
        errors: List[str] = []

        self._logger.info(
            "Starting benchmark | model=%s | runs=%d", resolved_name, runs
        )
        for i in range(runs):
            response = await self.generate(prompt, model_name=resolved_name)
            if response.success:
                latencies.append(response.latency)
            else:
                errors.append(response.error or "unknown error")
            self._logger.debug(
                "Benchmark run %d/%d | success=%s | latency=%.3fs",
                i + 1, runs, response.success, response.latency,
            )

        result = BenchmarkResult(
            model=resolved_name,
            runs=runs,
            successful_runs=len(latencies),
            avg_latency=(sum(latencies) / len(latencies)) if latencies else 0.0,
            min_latency=min(latencies) if latencies else 0.0,
            max_latency=max(latencies) if latencies else 0.0,
            errors=errors,
        )
        self._logger.info(
            "Benchmark complete | model=%s | success=%d/%d | avg_latency=%.3fs",
            resolved_name, result.successful_runs, runs, result.avg_latency,
        )
        return result

    async def shutdown(self) -> None:
        """
        Release resources held by the manager (provider connections, etc.).

        Should be called once during application teardown. Safe to call
        even if the provider has no real resources to release, since
        `LLMProvider.close()` implementations are expected to no-op
        gracefully in that case.
        """
        self._logger.info("Shutting down LLMManager...")
        try:
            await self._provider.close()
        except Exception as exc:  # noqa: BLE001 - shutdown must never raise
            self._logger.warning("Error during provider close(): %s", exc)
        self._logger.info("LLMManager shutdown complete.")

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _build_messages(
        system_prompt: Optional[str],
        history: Optional[Sequence[ChatMessage | Dict[str, str]]],
        user_prompt: str,
    ) -> List[ChatMessage]:
        """
        Assemble a normalized `List[ChatMessage]` from loosely-typed inputs.

        Centralizing this here means `chat()`, `chat_json()`, and
        `stream()` all build messages identically, avoiding duplicated
        normalization logic (and the drift that comes with it) across
        three near-identical method bodies.

        Args:
            system_prompt: Optional leading system instruction.
            history: Optional prior turns, as `ChatMessage` or plain dicts.
            user_prompt: The final user message to append.

        Returns:
            An ordered list of `ChatMessage`, ready to send to the provider.
        """
        messages: List[ChatMessage] = []
        if system_prompt:
            messages.append(ChatMessage(role="system", content=system_prompt))
        if history:
            for item in history:
                if isinstance(item, ChatMessage):
                    messages.append(item)
                else:
                    messages.append(ChatMessage(**item))
        messages.append(ChatMessage(role="user", content=user_prompt))
        return messages

    async def _execute(
        self,
        *,
        operation: Any,
        config: LLMConfig,
        request_id: str,
        context: str,
    ) -> LLMResponse:
        """
        Shared execution path for non-streaming generation methods.

        Wraps `operation()` with timeout enforcement, retry-with-backoff,
        latency measurement, and normalization into an `LLMResponse` --
        centralizing this logic here is what keeps `generate()`,
        `chat()`, and `chat_json()` each just a few lines of
        request-shaping code rather than duplicating try/except/retry
        scaffolding three times over.

        Args:
            operation: Zero-arg async callable performing the actual
                provider call; expected to return a raw dict with
                "content", "prompt_tokens", "completion_tokens".
            config: The effective `LLMConfig` for this call (used for
                model name and timeout).
            request_id: Correlation ID for logging.
            context: Short string identifying the calling method, for logs.

        Returns:
            A normalized `LLMResponse`. Failures are captured as
            `success=False` responses rather than propagated as
            exceptions, so callers get a uniform, easy-to-branch-on
            result type for ordinary operational failures.
        """
        self._logger.info(
            "[%s] %s start | model=%s | temperature=%.2f",
            request_id, context, config.model_name, config.temperature,
        )
        start = time.monotonic()

        async def _bounded_op() -> Dict[str, Any]:
            try:
                async with asyncio.timeout(config.timeout):
                    return await operation()
            except TimeoutError as exc:
                raise LLMTimeoutError(
                    f"'{context}' on '{config.model_name}' timed out after "
                    f"{config.timeout}s."
                ) from exc
            except Exception as exc:  # noqa: BLE001
                raise GenerationError(
                    f"'{context}' on '{config.model_name}' failed: {exc}"
                ) from exc

        try:
            raw = await _with_retries(
                _bounded_op,
                max_retries=self.MAX_RETRIES,
                base_delay=self._RETRY_BASE_DELAY,
                sleep_fn=self._sleep_fn,
                request_id=request_id,
                context=context,
            )
            latency = time.monotonic() - start
            prompt_tokens = int(raw.get("prompt_tokens", 0))
            completion_tokens = int(raw.get("completion_tokens", 0))

            self._logger.info(
                "[%s] %s success | model=%s | latency=%.3fs | tokens=%d",
                request_id, context, config.model_name, latency,
                prompt_tokens + completion_tokens,
            )
            return LLMResponse(
                success=True,
                content=raw.get("content", ""),
                model=config.model_name,
                prompt_tokens=prompt_tokens,
                completion_tokens=completion_tokens,
                total_tokens=prompt_tokens + completion_tokens,
                latency=latency,
                request_id=request_id,
            )
        except LLMError as exc:
            latency = time.monotonic() - start
            self._logger.error(
                "[%s] %s error | model=%s | latency=%.3fs | %s",
                request_id, context, config.model_name, latency, exc,
            )
            return LLMResponse(
                success=False,
                model=config.model_name,
                latency=latency,
                error=str(exc),
                request_id=request_id,
            )


# ============================================================================
# Usage Examples
# ============================================================================
#
# The examples below are illustrative only; they are not executed on
# import (guarded by `if __name__ == "__main__"`).
#

async def _example_basic_chat() -> None:
    """Example 1: Basic chat with the default active model."""
    manager = LLMManager()
    try:
        response = await manager.chat(
            "Explain the difference between asyncio.Queue and asyncio.Event.",
            system_prompt="You are a concise, precise Python expert.",
        )
        if response.success:
            print(f"[{response.model}] {response.content}")
        else:
            print(f"Chat failed: {response.error}")
    finally:
        await manager.shutdown()


async def _example_switch_model() -> None:
    """Example 2: Switch the active model, e.g. to route a coding task."""
    manager = LLMManager()
    try:
        manager.switch_model("qwen2.5-coder:3b")
        response = await manager.chat(
            "Write a Python function that reverses a linked list in place."
        )
        if response.success:
            print(response.content)
    finally:
        await manager.shutdown()


async def _example_streaming() -> None:
    """Example 3: Stream a response chunk-by-chunk."""
    manager = LLMManager()
    try:
        async for chunk in manager.stream(
            "Write a short poem about distributed systems.",
            model_name="qwen2.5:3b",
        ):
            print(chunk, end="", flush=True)
        print()
    finally:
        await manager.shutdown()


async def _example_json_mode() -> None:
    """Example 4: Get a structured JSON response for downstream parsing."""
    manager = LLMManager()
    try:
        response = await manager.chat_json(
            "Extract the entities from: 'Ada Lovelace worked with Charles Babbage.'",
            system_prompt=(
                'Respond ONLY with JSON in the form: '
                '{"entities": [{"name": str, "role": str}]}'
            ),
        )
        if response.success:
            import json
            data = json.loads(response.content)
            print(data)
        else:
            print(f"JSON generation failed: {response.error}")
    finally:
        await manager.shutdown()


if __name__ == "__main__":  # pragma: no cover
    asyncio.run(_example_basic_chat())
