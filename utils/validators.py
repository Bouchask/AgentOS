"""Pure validation helpers for boundaries that do not warrant a Pydantic model."""
from __future__ import annotations
import json
import re
from typing import Any
from .constants import MAX_CHAT_MESSAGE_CHARACTERS

_TOOL_NAME = re.compile(r"^[a-z][a-z0-9_-]{0,127}$")
def validate_prompt(value: object) -> str:
    """Return a normalized non-empty prompt or raise ``ValueError``."""
    if not isinstance(value, str) or not (result := value.strip()): raise ValueError("prompt must be a non-empty string")
    if len(result) > MAX_CHAT_MESSAGE_CHARACTERS: raise ValueError("prompt exceeds configured size limit")
    return result
def validate_tool_name(value: object) -> str:
    """Validate a logical capability identifier, never a command or path."""
    if not isinstance(value, str) or not _TOOL_NAME.fullmatch(value): raise ValueError("invalid tool name")
    return value
def ensure_json(value: Any) -> None:
    """Raise ``ValueError`` when a payload cannot cross a JSON transport."""
    try: json.dumps(value)
    except (TypeError, ValueError) as exc: raise ValueError("value must be JSON-serializable") from exc
