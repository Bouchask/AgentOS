"""Tool-schema tests."""
from schemas.tool import ToolResponse
def test_tool_response_accepts_json_output(): assert ToolResponse(success=True, tool_name="search", output={"items": []}).success
