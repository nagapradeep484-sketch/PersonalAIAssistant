
import pytest
from unittest.mock import patch, MagicMock

from agents.supervisor import (
    route_to_agent,
    research_worker,
    planning_worker,
    rag_worker,
    assistant_worker
)


# Test 1: Research routing
def test_route_to_research():
    state = {"next_agent": "research"}

    result = route_to_agent(state)

    assert result == "research"


# Test 2: Planner routing
def test_route_to_planner():
    state = {"next_agent": "planner"}

    result = route_to_agent(state)

    assert result == "planner"


# Test 3: RAG routing
def test_route_to_rag():
    state = {"next_agent": "rag"}

    result = route_to_agent(state)

    assert result == "rag"


# Test 4: Assistant routing
def test_route_to_assistant():
    state = {"next_agent": "assistant"}

    result = route_to_agent(state)

    assert result == "assistant"


# Test 5: Invalid agent routing
def test_invalid_agent():
    state = {"next_agent": "unknown"}

    with pytest.raises(ValueError):
        route_to_agent(state)


# Test 6: Research worker
@patch("agents.supervisor.research_agent")
def test_research_worker(mock_research):

    mock_research.return_value = "Research report"

    state = {
        "user_request": "Research Agentic AI"
    }

    result = research_worker(state)

    mock_research.assert_called_once_with(
        "Research Agentic AI"
    )

    assert result["agent_result"] == "Research report"


# Test 7: Planning worker
@patch("agents.supervisor.create_plan")
def test_planning_worker(mock_planner):

    mock_plan = MagicMock()

    mock_plan.model_dump_json.return_value = '{"main_goal": "Build AI"}'

    mock_planner.return_value = mock_plan

    state = {
        "user_request": "Create an AI project plan"
    }

    result = planning_worker(state)

    mock_planner.assert_called_once_with(
        "Create an AI project plan"
    )

    assert result["agent_result"] == '{"main_goal": "Build AI"}'


# Test 8: RAG worker
@patch("agents.supervisor.search_pdf")
def test_rag_worker(mock_search):

    mock_search.return_value = "PDF search result"

    state = {
        "user_request": "Explain the uploaded PDF"
    }

    result = rag_worker(state)

    mock_search.assert_called_once_with(
        "Explain the uploaded PDF"
    )

    assert result["agent_result"] == "PDF search result"


# Test 9: Assistant worker
@patch("agents.supervisor.run_assistant")
def test_assistant_worker(mock_assistant):

    mock_assistant.return_value = "Assistant response"

    state = {
        "user_request": "Hello",
        "thread_id": "test-thread-123"
    }

    result = assistant_worker(state)

    mock_assistant.assert_called_once_with(
        "Hello",
        thread_id="test-thread-123"
    )

    assert result["agent_result"] == "Assistant response"
