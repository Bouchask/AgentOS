"""Transport-level authentication and tenant-isolation policy."""

from __future__ import annotations

import hashlib
import hmac
from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True, slots=True)
class TenantContext:
    """Validated request identity carried into application services."""

    tenant_id: str
    subject: str = "api-client"


def authenticate(request: Any, settings: Any) -> TenantContext | None:
    """Validate optional API-key authentication and return a tenant context.

    Authentication is opt-in for local development.  When enabled, the API key
    is compared in constant time and the tenant identifier is required, keeping
    tenant boundaries explicit rather than inferred from request payloads.
    """
    if not settings.require_api_key:
        return TenantContext(request.headers.get("X-Tenant-ID", "local"))
    supplied = request.headers.get("X-API-Key", "")
    expected = settings.api_key or ""
    if not expected or not hmac.compare_digest(hashlib.sha256(supplied.encode()).digest(), hashlib.sha256(expected.encode()).digest()):
        return None
    tenant_id = request.headers.get("X-Tenant-ID", "").strip()
    return TenantContext(tenant_id) if tenant_id else None
