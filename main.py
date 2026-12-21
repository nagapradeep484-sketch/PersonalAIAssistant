
import os

from dotenv import load_dotenv

from langchain_groq import ChatGroq
from langchain_core.messages import SystemMessage, HumanMessage

from langgraph.graph import StateGraph, START, MessagesState
from langgraph.prebuilt import ToolNode, tools_condition
from langgraph.checkpoint.sqlite import SqliteSaver

from memory import search_memory, remember
from tools import tools


# Load environment variables
load_dotenv()


# Initialize Groq LLM
llm = ChatGroq(
    model="openai/gpt-oss-120b",
    api_key=os.getenv("GROQ_API_KEY"),
    temperature=0
)


# Bind all available tools
llm_with_tools = llm.bind_tools(tools)


# Main AI Agent
def agent(state: MessagesState):

    # Get latest user message
    user_message = next(
        (
            message.content
            for message in reversed(state["messages"])
            if isinstance(message, HumanMessage)
        ),
        ""
    )

    # Retrieve long-term memories
    memories = search_memory(user_message)

    memory_context = "\n".join(memories)

    # System instructions
    system_message = SystemMessage(
        content=f"""
You are an intelligent Personal AI Assistant.

You can use the following tools:

1. Calculator:
   Perform mathematical calculations.

2. Date and Time:
   Get the current system date and time.

3. Web Search:
   Search the internet for current information.

4. PDF Search:
   Search uploaded PDF documents and retrieve relevant information.

5. Planning Agent:
   Generate structured execution plans for user goals.

PLANNING AGENT INSTRUCTIONS:

When the user asks you to:
- Create a plan.
- Break a goal into smaller tasks.
- Prepare a project roadmap.
- Organize work step by step.
- Identify task dependencies and priorities.

You MUST call the create_execution_plan tool.

Do not generate your own replacement plan when this tool is available.

After receiving the planning tool's result:
- Present the main goal.
- Explain each task clearly.
- Show task IDs.
- Show priorities.
- Show dependencies.
- Show expected results.

Do not claim that tasks have been executed.
The Planning Agent only generates execution plans.

PDF INSTRUCTIONS:

When the user asks questions about uploaded PDFs,
use the pdf_search tool.

Answer using the retrieved PDF content.
Do not invent information that is not present
in the retrieved documents.

MEMORY INSTRUCTIONS:

Use retrieved long-term memories when relevant.

Do not expose irrelevant memory information.

GENERAL INSTRUCTIONS:

- Understand the user's request before selecting tools.
- Use tools whenever necessary.
- Provide beginner-friendly explanations.
- Never claim an operation succeeded without confirmation.

LONG-TERM MEMORIES:

{memory_context}
"""
    )

    # Invoke LLM
    response = llm_with_tools.invoke(
        [system_message] + state["messages"]
    )

    return {
        "messages": [response]
    }


# Build LangGraph workflow
builder = StateGraph(MessagesState)


# Register nodes
builder.add_node("agent", agent)
builder.add_node("tools", ToolNode(tools))


# Define workflow
builder.add_edge(START, "agent")

builder.add_conditional_edges(
    "agent",
    tools_condition
)

builder.add_edge("tools", "agent")


# Compile graph with SQLite persistent memory
with SqliteSaver.from_conn_string("memory.db") as checkpointer:

    graph = builder.compile(
        checkpointer=checkpointer
    )

    config = {
        "configurable": {
            "thread_id": "user-2"
        }
    }

    print("\n====================================")
    print(" PERSONAL AI ASSISTANT")
    print("====================================")

    print("\nAvailable features:")
    print("- Calculator")
    print("- Date and Time")
    print("- Web Search")
    print("- PDF RAG")
    print("- Long-term Memory")
    print("- SQLite Conversation Memory")
    print("- Planning Agent")

    print("\nType 'exit' to stop.")
    print("Use 'remember <text>' to save a memory.")

    while True:

        user_input = input("\nYou: ").strip()

        if not user_input:
            continue

        if user_input.lower() == "exit":
            print("\nAssistant stopped.")
            break

        # Save long-term memory
        if user_input.lower().startswith("remember "):

            remember(user_input[9:])

            continue

        try:

            result = graph.invoke(
                {
                    "messages": [
                        ("user", user_input)
                    ]
                },
                config=config
            )

            # Display final assistant response
            print(
                "\nAI:",
                result["messages"][-1].content
            )

        except Exception as error:

            print("\nAssistant Error:", error)
