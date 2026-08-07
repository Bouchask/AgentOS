"""Regression coverage for FastAPI dependency parameter resolution."""

import pytest

pytest.importorskip("fastapi")

from backend.dependencies import get_dependencies
from backend.app import create_app


def test_dependency_uses_request_object_instead_of_query_parameter() -> None:
    """FastAPI must classify the dependency input as its request object."""
    from fastapi import Request
    from typing import get_type_hints

    assert get_type_hints(get_dependencies)["request"] is Request


def test_valid_chat_payload_is_not_rejected_for_request_query_parameter() -> None:
    """A correctly shaped dashboard request reaches orchestration validation."""
    from fastapi.testclient import TestClient

    with TestClient(create_app()) as client:
        response = client.post(
            "/chat",
            json={"message": "hello", "user_id": "dashboard-user", "session_id": "test"},
        )
    assert response.status_code != 422
