"""API-key and tenant isolation policy tests."""
from types import SimpleNamespace
from config.settings import APISettings
from backend.security import authenticate

def test_optional_auth_provides_local_tenant():
    request = SimpleNamespace(headers={"X-Tenant-ID": "tenant-a"})
    assert authenticate(request, APISettings()).tenant_id == "tenant-a"

def test_enabled_auth_rejects_invalid_key():
    request = SimpleNamespace(headers={"X-API-Key": "wrong", "X-Tenant-ID": "tenant-a"})
    assert authenticate(request, APISettings(api_key="a" * 16, require_api_key=True)) is None
