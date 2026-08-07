"""Pure validator tests."""
import pytest
from utils.validators import ensure_json, validate_prompt, validate_tool_name
def test_validators_enforce_safe_boundaries():
    assert validate_prompt(" hi ") == "hi"; assert validate_tool_name("safe_tool") == "safe_tool"; ensure_json({"x": 1})
    with pytest.raises(ValueError): validate_tool_name("../bad")
