from __future__ import annotations
 
import json
from typing import Any
 
import requests
 
from src.config import MODEL, OLLAMA_CHAT_URL
from src.rag_app import retrieve_context
 
 
# Fictional training data. Do not use real employee information here.
EMPLOYEE_DB = {
    "E001": {"name": "John", "leave_balance": 12},
    "E002": {"name": "Alice", "leave_balance": 8},
}
 
TOOLS = [
    {
        "name": "get_leave_balance",
        "description": "Retrieve the leave balance of an employee",
    },
    {
        "name": "get_leave_policy",
        "description": "Retrieve the annual leave policy",
    },
]
 
 
def get_leave_balance(employee_id: str) -> dict[str, Any]:
    """Mock tool returning a fictional employee's leave balance."""
    employee = EMPLOYEE_DB.get(employee_id)
    if employee is None:
        return {"error": "Employee not found"}
    return {
        "employee": employee["name"],
        "leave_balance": employee["leave_balance"],
    }
 
 
def get_leave_policy() -> list[dict[str, Any]]:
    """Retrieve policy context from the RAG knowledge base."""
    return retrieve_context("Annual leave entitlement and leave application process")
 
 
def _ask_model_for_tool(user_query: str) -> dict[str, Any]:
    prompt = f"""You are an Enterprise HR Agent.
Choose the appropriate tool for the user request.
Available tools:
{json.dumps(TOOLS, indent=2)}
 
For a leave-balance request, choose get_leave_balance and provide employee_id.
For a policy question, choose get_leave_policy.
If no tool is needed, choose none.
Return ONLY a JSON object with keys "tool" and "arguments".
Never invent an employee ID. If the request does not identify an employee,
choose none.
 
User request: {user_query}
"""
    response = requests.post(
        OLLAMA_CHAT_URL,
        json={
            "model": MODEL,
            "messages": [{"role": "user", "content": prompt}],
            "stream": False,
            "format": "json",
        },
        timeout=180,
    )
    response.raise_for_status()
    decision = json.loads(response.json()["message"]["content"])
    if not isinstance(decision, dict):
        raise ValueError("Model decision must be a JSON object.")
    return decision
 
 
def agent_response(user_query: str) -> dict[str, Any]:
    """Ask the model to select a tool, validate the decision, then execute it."""
    if not isinstance(user_query, str) or not user_query.strip():
        raise ValueError("User query must not be empty.")
 
    decision = _ask_model_for_tool(user_query)
    tool_name = decision.get("tool")
    arguments = decision.get("arguments", {})
 
    if not isinstance(arguments, dict):
        raise ValueError("Tool arguments must be a JSON object.")
 
    # Allowlist tools and validate arguments outside the LLM.
    if tool_name == "get_leave_balance":
        employee_id = arguments.get("employee_id")
        if not isinstance(employee_id, str) or not employee_id.strip():
            raise ValueError("get_leave_balance requires an employee_id.")
        tool_result = get_leave_balance(employee_id)
    elif tool_name == "get_leave_policy":
        if arguments:
            raise ValueError("get_leave_policy does not accept arguments.")
        tool_result = get_leave_policy()
    elif tool_name == "none":
        if arguments:
            raise ValueError("The none decision must not include arguments.")
        tool_result = None
    else:
        raise ValueError(f"Unsupported tool: {tool_name}")
 
    return {
        "query": user_query,
        "decision": {"tool": tool_name, "arguments": arguments},
        "tool_result": tool_result,
    }
 
 
if __name__ == "__main__":
    query = input("Enter HR Agent query: ").strip()
    try:
        result = agent_response(query)
        print(json.dumps(result, indent=2))
    except (ValueError, requests.RequestException, json.JSONDecodeError) as exc:
        print(f"Agent request failed safely: {exc}")
 