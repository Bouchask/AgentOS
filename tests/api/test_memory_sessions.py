"""API tests for listing and continuing saved sessions."""

import pytest

pytest.importorskip("fastapi")

from types import SimpleNamespace

from backend.app import create_app


class FakeMemory:
    """Small memory double exposing the routes' repository boundary."""

    async def sessions(self):
        return ("local:older", "local:current", "other:hidden")

    async def get_history(self, session_id):
        return [{"role": "user", "content": f"history for {session_id}"}]


class FakeLLM:
    """Lifecycle-safe model double for the application factory test."""

    async def shutdown(self):
        return None


def make_dependencies(settings, logger):
    """Build only the collaborators required by the memory route test."""
    return SimpleNamespace(
        settings=settings,
        logger=logger,
        memory=FakeMemory(),
        llm_manager=FakeLLM(),
    )


def test_memory_session_list_is_tenant_scoped():
    """The public list strips the local tenant prefix and hides other tenants."""
    from fastapi.testclient import TestClient

    with TestClient(create_app(dependency_factory=make_dependencies)) as client:
        response = client.get("/memory")

    assert response.status_code == 200
    assert response.json()["data"] == ["older", "current"]


def test_memory_session_can_be_loaded_by_the_dashboard():
    """Selecting a saved ID returns its history through the existing endpoint."""
    from fastapi.testclient import TestClient

    with TestClient(create_app(dependency_factory=make_dependencies)) as client:
        response = client.get("/memory/older")

    assert response.status_code == 200
    assert response.json()["data"][0]["content"] == "history for local:older"
