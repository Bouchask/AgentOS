"""Application shutdown contract tests."""
import pytest
pytest.importorskip("fastapi")
from backend.app import create_app
def test_factory_exposes_lifespan(): assert create_app().router.lifespan_context is not None
