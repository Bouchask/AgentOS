"""Response-schema tests."""
from schemas.response import ErrorResponse, HealthResponse
def test_response_defaults_are_safe():
    assert ErrorResponse(error="bad").success is False
    assert HealthResponse(status="healthy").latency_ms == 0
