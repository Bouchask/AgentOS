"""Metrics/audit seam tests."""
import pytest
from backend.observability import RequestObservability

@pytest.mark.asyncio
async def test_observability_snapshots_requests():
    import logging
    metrics = RequestObservability(logging.getLogger("test-observability"))
    await metrics.observe("GET", "/health", 200, 1.2)
    assert (await metrics.snapshot())["requests"]["GET /health 200"] == 1
