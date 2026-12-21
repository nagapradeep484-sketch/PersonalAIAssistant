import os
from dotenv import load_dotenv

from langchain_groq import ChatGroq
from langchain_core.messages import SystemMessage, HumanMessage
from langgraph.graph import StateGraph, START, MessagesState
from langgraph.prebuilt import ToolNode, tools_condition
from langgraph.checkpoint.sqlite import SqliteSaver

from memory import search_memory
from tools import tools


load_dotenv()


# 1. Initialize LLM
llm = ChatGroq(
    model="openai/gpt-oss-120b",
    api_key=os.getenv("GROQ_API_KEY"),
    temperature=0
)

llm_with_tools = llm.bind_tools(tools)


# 2. Assistant Node
def assistant_node(state: MessagesState):

    user_message = next(
        (
            message.content
            for message in reversed(state["messages"])
            if isinstance(message, HumanMessage)
        ),
        ""
    )

    memories = search_memory(user_message)
    memory_context = "\n".join(memories)

    system_message = SystemMessage(
        content=f"""
You are an intelligent Personal AI Assistant.

You can use these tools:

1. Calculator
2. Date and Time
3. Web Search
4. PDF Search
5. Planning Agent

Use tools whenever necessary.

MEMORY INSTRUCTIONS:

Use retrieved long-term memories when relevant.
Do not expose irrelevant memories.

GENERAL INSTRUCTIONS:

- Understand the user's request.
- Provide beginner-friendly explanations.
- Never claim an operation succeeded without confirmation.

LONG-TERM MEMORIES:

{memory_context}
"""
    )

    response = llm_with_tools.invoke(
        [system_message] + state["messages"]
    )

    return {"messages": [response]}


# 3. Build Assistant Graph
builder = StateGraph(MessagesState)

builder.add_node("assistant", assistant_node)
builder.add_node("tools", ToolNode(tools))

builder.add_edge(START, "assistant")

builder.add_conditional_edges(
    "assistant",
    tools_condition
)

builder.add_edge("tools", "assistant")




# 4. Run Assistant
def run_assistant(
    user_request: str,
    thread_id: str = "supervisor-assistant"
):

    with SqliteSaver.from_conn_string("memory.db") as checkpointer:

        graph = builder.compile(
            checkpointer=checkpointer
        )

        config = {
            "configurable": {
                "thread_id": thread_id
            }
        }

        result = graph.invoke(
            {
                "messages": [
                    ("user", user_request)
                ]
            },
            config=config
        )

        return result["messages"][-1].content
