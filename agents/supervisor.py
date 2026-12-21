
import os

from typing import TypedDict, Literal

from dotenv import load_dotenv
from agents.research_agent import research_agent
from planner import create_plan
from agents.assistant_agent import run_assistant
from rag import search_pdf

from langchain_groq import ChatGroq
from langchain_core.prompts import ChatPromptTemplate
from pydantic import BaseModel, Field
from langgraph.graph import StateGraph, START, END


# Load environment variables
load_dotenv()


# 1. Define Supervisor State
class SupervisorState(TypedDict):

    user_request: str

    thread_id: str

    next_agent: str

    agent_result: str

    final_response: str


# 2. Define Supervisor Decision Structure
class SupervisorDecision(BaseModel):

    next_agent: Literal[
        "assistant",
        "research",
        "planner",
        "rag"
    ] = Field(
        description="The agent selected to handle the user request"
    )

    reason: str = Field(
        description="Why this agent was selected"
    )


# 3. Initialize Groq LLM
llm = ChatGroq(
    model="openai/gpt-oss-120b",
    api_key=os.getenv("GROQ_API_KEY"),
    temperature=0
)


# 4. Create Structured LLM
supervisor_llm = llm.with_structured_output(
    SupervisorDecision
)


# 5. Define Supervisor Prompt
supervisor_prompt = ChatPromptTemplate.from_messages([

    (
        "system",
        """
        You are the Supervisor Agent of a Personal AI Assistant.

        Your responsibility is to analyze user requests
        and select the most appropriate agent.

        Available agents:

        1. assistant:
           Handles general conversations, calculations,
           date and time, and other ordinary requests.

        2. research:
           Handles web research, latest developments,
           technical research, and information gathering.

        3. planner:
           Handles project roadmaps, execution plans,
           task breakdowns, priorities, and dependencies.

        4. rag:
           Handles questions about uploaded PDF documents.

        Routing rules:

        - Select research for explicit research requests.
        - Select planner for planning and roadmap requests.
        - Select rag for questions about uploaded PDFs.
        - Select assistant for general questions.

        Select exactly one agent.

        Do not perform the user's task yourself.

        Return the selected agent and your reason.
        """
    ),

    (
        "human",
        "User Request: {user_request}"
    )

])


# 6. Create Supervisor Decision Chain
supervisor_chain = (
    supervisor_prompt
    | supervisor_llm
)


# 7. Supervisor Decision Function
def supervisor_decision(state: SupervisorState):

    print("\nSupervisor Agent is analyzing the request...")

    decision = supervisor_chain.invoke({

        "user_request": state["user_request"]

    })

    print("\nSelected Agent:", decision.next_agent)

    print("Reason:", decision.reason)

    return {

        "next_agent": decision.next_agent

    }

# 8. Conditional Routing Function
def route_to_agent(state: SupervisorState):

    next_agent = state["next_agent"]

    if next_agent == "research":
        return "research"

    elif next_agent == "planner":
        return "planner"

    elif next_agent == "rag":
        return "rag"

    elif next_agent == "assistant":
        return "assistant"

    else:
        raise ValueError(
            f"Invalid agent selected: {next_agent}"
        )

# 9. Research Worker
def research_worker(state: SupervisorState):

    print("\nResearch Worker Started...")

    result = research_agent(
        state["user_request"]
    )

    return {
        "agent_result": result
    }


# 10. Planning Worker
def planning_worker(state: SupervisorState):

    print("\nPlanning Worker Started...")

    plan = create_plan(
        state["user_request"]
    )

    result = plan.model_dump_json(indent=2)

    return {
        "agent_result": result
    }


# 11. RAG Worker
def rag_worker(state: SupervisorState):

    print("\nRAG Worker Started...")

    result = search_pdf(
        state["user_request"]
    )

    return {
        "agent_result": result
    }




# 12. Assistant Worker
def assistant_worker(state: SupervisorState):

    print("\nAssistant Worker Started...")

    response = run_assistant(
        state["user_request"],
        thread_id=state["thread_id"]
    )

    return {
        "agent_result": response
    }

# 13. Build Supervisor Graph

builder = StateGraph(SupervisorState)


# Register Supervisor Node
builder.add_node(
    "supervisor",
    supervisor_decision
)


# Register Worker Nodes
builder.add_node(
    "research",
    research_worker
)

builder.add_node(
    "planner",
    planning_worker
)

builder.add_node(
    "rag",
    rag_worker
)

builder.add_node(
    "assistant",
    assistant_worker
)


# Connect START to Supervisor
builder.add_edge(
    START,
    "supervisor"
)


# Conditional Routing
builder.add_conditional_edges(
    "supervisor",
    route_to_agent,
    {
        "research": "research",
        "planner": "planner",
        "rag": "rag",
        "assistant": "assistant"
    }
)


# Connect Workers to END
builder.add_edge("research", END)
builder.add_edge("planner", END)
builder.add_edge("rag", END)
builder.add_edge("assistant", END)


# Compile Supervisor Graph
supervisor_graph = builder.compile()


# 14. Execute Supervisor Graph
def run_supervisor(
    user_request: str,
    thread_id: str = "supervisor-assistant"
):

    print("\n================================")
    print(" SUPERVISOR AGENT")
    print("================================")

    initial_state: SupervisorState = {

        "user_request": user_request,

        "thread_id": thread_id,

        "next_agent": "",

        "agent_result": "",

        "final_response": ""

    }

    result = supervisor_graph.invoke(
        initial_state
    )

    final_response = result["agent_result"]

    return final_response
