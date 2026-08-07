"""Provider-agnostic contracts for language-model communication."""
from __future__ import annotations
from abc import ABC, abstractmethod
from collections.abc import AsyncIterator, Sequence
from pydantic import BaseModel, ConfigDict, Field

class ProviderConfig(BaseModel):
    """Immutable transport-independent configuration for a model provider."""
    model_config = ConfigDict(frozen=True)
    provider_name: str = Field(min_length=1)
    model_name: str = Field(min_length=1)
    temperature: float = Field(default=0.2, ge=0, le=2)
    context_limit: int = Field(default=8_192, gt=0)
    timeout_seconds: float = Field(default=30, gt=0, le=300)

class ChatMessage(BaseModel):
    """One role-scoped message supplied to a chat provider."""
    model_config = ConfigDict(frozen=True)
    role: str = Field(pattern=r"^(system|user|assistant|tool)$")
    content: str = Field(min_length=1)

class ProviderResponse(BaseModel):
    """Normalized successful or failed provider response."""
    model_config = ConfigDict(frozen=True)
    success: bool
    content: str = ""
    model: str | None = None
    error: str | None = None
    metadata: dict[str, object] = Field(default_factory=dict)

class LLMProvider(ABC):
    """Abstract boundary implemented by local and remote model providers."""
    @property
    @abstractmethod
    def config(self) -> ProviderConfig: """Return immutable provider configuration."""
    @abstractmethod
    async def chat(self, messages: Sequence[ChatMessage], *, temperature: float | None = None) -> ProviderResponse:
        """Generate a chat completion from validated messages."""
    @abstractmethod
    async def generate(self, prompt: str, *, system_prompt: str | None = None, temperature: float | None = None) -> ProviderResponse:
        """Generate text from a prompt."""
    @abstractmethod
    async def stream(self, messages: Sequence[ChatMessage], *, temperature: float | None = None) -> AsyncIterator[str]:
        """Yield generated text chunks."""
    @abstractmethod
    async def health_check(self) -> bool:
        """Return provider reachability without raising for normal outages."""
