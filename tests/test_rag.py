 
import pytest
 
from src.rag_app import ask_question, retrieve_context
 
 
@pytest.mark.integration
def test_leave_policy_retrieval():
    sources = [item["source"] for item in retrieve_context("How many annual leave days?")]
    assert "leave_policy.txt" in sources
 
 
@pytest.mark.integration
def test_reimbursement_retrieval():
    sources = [
        item["source"]
        for item in retrieve_context("What is the meal reimbursement limit?")
    ]
    assert "reimbursement_policy.txt" in sources
 
 
@pytest.mark.integration
def test_work_from_home_retrieval():
    sources = [
        item["source"]
        for item in retrieve_context("How many days can employees work from home?")
    ]
    assert "work_from_home.txt" in sources
 
 
@pytest.mark.integration
def test_leave_answer_is_supported_by_policy():
    result = ask_question("How many annual leave days?")
    assert "20" in result["answer"]
    assert "leave_policy.txt" in result["sources"]
 
 
@pytest.mark.integration
def test_meal_reimbursement_answer_is_supported_by_policy():
    result = ask_question("What is the meal reimbursement limit?")
    assert "500" in result["answer"]
    assert "reimbursement_policy.txt" in result["sources"]
 
 
def test_empty_question_is_rejected():
    with pytest.raises(ValueError, match="must not be empty"):
        retrieve_context("   ")