"""Structured logger tests."""
import logging
from utils.logger import JsonFormatter
def test_json_formatter_includes_correlation_fields():
    record = logging.LogRecord("x", logging.INFO, "", 0, "message", (), None); record.request_id = "r"  # type: ignore[attr-defined]
    assert '"request_id": "r"' in JsonFormatter().format(record)
