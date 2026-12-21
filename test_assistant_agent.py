
from unittest.mock import patch, MagicMock

from langchain_core.messages import HumanMessage

from agents.assistant_agent import assistant_node


@patch("agents.assistant_agent.llm_with_tools.invoke")
@patch("agents.assistant_agent.search_memory")
def test_assistant_node_success(mock_memory, mock_llm):

    mock_memory.return_value = [
        "User is building a Personal AI Assistant"
    ]

    mock_response = MagicMock()
    mock_response.content = "Hello! How can I help you?"

    mock_llm.return_value = mock_response

    state = {
        "messages": [
            HumanMessage(content="Hello")
        ]
    }

    result = assistant_node(state)

    mock_memory.assert_called_once_with("Hello")
    mock_llm.assert_called_once()

    assert "messages" in result
    assert result["messages"][0].content == (
        "Hello! How can I help you?"
    )


@patch("agents.assistant_agent.llm_with_tools.invoke")
@patch("agents.assistant_agent.search_memory")
def test_assistant_node_empty_memory(mock_memory, mock_llm):

    mock_memory.return_value = []

    mock_response = MagicMock()
    mock_response.content = "I am your personal assistant."

    mock_llm.return_value = mock_response

    state = {
        "messages": [
            HumanMessage(content="Who are you?")
        ]
    }

    result = assistant_node(state)

    mock_memory.assert_called_once_with("Who are you?")

    assert result["messages"][0].content == (
        "I am your personal assistant."
    )
