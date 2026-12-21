
import os
from datetime import datetime

from langchain_core.tools import tool
from tavily import TavilyClient

from rag import search_pdf
from planner import create_plan


@tool
def calculator(a: float, b: float) -> float:
    """Multiply two numbers."""
    return a * b


@tool
def get_datetime() -> str:
    """Get the current system date and time."""
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")


@tool
def web_search(query: str) -> str:
    """Search the internet for current information."""
    client = TavilyClient(
        api_key=os.getenv("TAVILY_API_KEY")
    )
    response = client.search(query=query)
    return str(response["results"][:3])


@tool
def pdf_search(query: str) -> str:
    """Search uploaded PDF documents and retrieve relevant information."""
    return search_pdf(query)


@tool
def create_execution_plan(user_request: str) -> str:
    """Create a structured execution plan for a user's goal, including tasks, priorities, dependencies and expected results."""
    plan = create_plan(user_request)

    return plan.model_dump_json(indent=2)


tools = [
    calculator,
    get_datetime,
    web_search,
    pdf_search,
    create_execution_plan
]
