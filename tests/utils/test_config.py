"""Settings tests."""
import pytest
from utils.config import Settings
def test_settings_validate_bounds():
    assert Settings(environment="test").environment == "test"
    with pytest.raises(Exception): Settings(memory_turn_limit=0)
