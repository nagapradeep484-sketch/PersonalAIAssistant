
from unittest.mock import patch

import agents.research_agent as research_module


@patch("agents.research_agent.research_chain.invoke")
@patch("agents.research_agent.search_tool.invoke")
def test_research_agent_success(mock_search, mock_chain):

    mock_search.return_value = [
        {"title": "Agentic AI developments"}
    ]

    mock_chain.return_value = (
        "Agentic AI research report"
    )

    result = research_module.research_agent(
        "Latest developments in Agentic AI"
    )

    mock_search.assert_called_once_with({
        "query": "Latest developments in Agentic AI"
    })

    mock_chain.assert_called_once()

    assert isinstance(result, str)
    assert result == "Agentic AI research report"


@patch("agents.research_agent.search_tool.invoke")
def test_research_agent_search_failure(mock_search):

    mock_search.side_effect = Exception(
        "Tavily connection failed"
    )

    try:
        research_module.research_agent(
            "Agentic AI"
        )
    except Exception as error:
        assert str(error) == "Tavily connection failed"
    else:
        assert False, "Expected an exception"
