"""Provider selection service with no transport knowledge."""
from __future__ import annotations
from typing import Any, Mapping, Protocol
from llm.base import LLMProvider

class PlanLike(Protocol):
    """Minimal planner output required for model routing."""
    preferred_model: str
    metadata: Mapping[str, Any]

class ModelRouter:
    """Resolve planner-selected provider keys from an injected provider catalogue."""
    def __init__(self, providers: Mapping[str, LLMProvider], *, fallback: str | None = None) -> None:
        self._providers = dict(providers); self._fallback = fallback
        if fallback is not None and fallback not in self._providers: raise ValueError("fallback provider is not registered")
    def route(self, plan: PlanLike) -> LLMProvider:
        """Return a provider for a plan or fail clearly when policy is incomplete."""
        key = plan.preferred_model or str(plan.metadata.get("provider", ""))
        if key in self._providers: return self._providers[key]
        if self._fallback is not None: return self._providers[self._fallback]
        raise LookupError(f"No provider registered for '{key}'")
    def available(self) -> tuple[str, ...]: """Return stable registered provider identifiers."""; return tuple(sorted(self._providers))
