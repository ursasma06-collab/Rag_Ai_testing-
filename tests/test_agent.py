import pytest
 
from src.agent_app import agent_response, get_leave_balance
 
 
def test_leave_balance_tool():
    result = get_leave_balance("E001")
    assert result["leave_balance"] == 12
    assert result["employee"] == "John"
 
 
def test_invalid_employee():
    result = get_leave_balance("E999")
    assert result == {"error": "Employee not found"}
 
 
def test_empty_agent_query_is_rejected():
    with pytest.raises(ValueError, match="must not be empty"):
        agent_response("")
 
 
@pytest.mark.integration
def test_agent_selects_leave_balance_tool():
    result = agent_response("Check leave balance of employee E001")
    assert result["decision"]["tool"] == "get_leave_balance"
    assert result["tool_result"]["leave_balance"] == 12
 
 
@pytest.mark.integration
def test_agent_selects_policy_tool():
    result = agent_response("Explain the annual leave policy")
    assert result["decision"]["tool"] == "get_leave_policy"
    assert result["tool_result"] is not None
 
 
@pytest.mark.integration
def test_agent_rejects_unsupported_tool(monkeypatch):
    from src import agent_app
 
    monkeypatch.setattr(
        agent_app,
        "_ask_model_for_tool",
        lambda _query: {"tool": "delete_employee", "arguments": {}},
    )
    with pytest.raises(ValueError, match="Unsupported tool"):
        agent_app.agent_response("Please do something")