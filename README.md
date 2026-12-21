# Personal AI Assistant – Agentic AI System

An intelligent, multi-agent Personal AI Assistant built using Python, LangChain, LangGraph, and Groq. The system uses a Supervisor Agent to understand user requests and route them to specialized agents for general assistance, web research, task planning, and PDF-based question answering.

## Overview

Personal AI Assistant is an Agentic AI application designed to perform multiple tasks through specialized AI agents.

Instead of depending on a single AI workflow, the application uses a Supervisor architecture that selects the appropriate agent based on the user's request.

The system also supports conversation persistence, long-term memory, structured planning, document retrieval, and external tool integration.

## Key Features

- **Supervisor Agent:** Analyzes user requests and selects the appropriate specialized agent.
- **Assistant Agent:** Handles general conversations and invokes tools when necessary.
- **Research Agent:** Performs web research using Tavily Search and generates structured research reports.
- **Planning Agent:** Converts complex goals into structured execution plans with priorities and dependencies.
- **PDF RAG:** Retrieves relevant information from uploaded PDF documents using vector search.
- **Conversation Memory:** Maintains conversation history using SQLite checkpointing and thread IDs.
- **Long-Term Memory:** Stores and retrieves relevant user information.
- **Tool Integration:** Supports calculations, date and time, web search, PDF search, and execution planning.
- **Structured Output:** Uses Pydantic models to validate generated execution plans and supervisor decisions.
- **Error Handling:** Provides centralized error handling.
- **Logging and Monitoring:** Supports application monitoring.
- **Automated Testing:** Uses pytest and mocking to test individual components.

## System Architecture

```text
                  USER
                    |
                    v
          SUPERVISOR AGENT
                    |
          Analyzes User Request
                    |
                    v
           AGENT SELECTION
                    |
       +------------+------------+
       |            |            |
       v            v            v
   ASSISTANT     RESEARCH     PLANNER
     AGENT        AGENT        AGENT
       |            |            |
       |            v            |
       |       TAVILY SEARCH     |
       |            |            |
       |            v            |
       |       RESEARCH REPORT   |
       |                         |
       +------------+------------+
                    |
                    v
                 PDF RAG
                    |
                    v
              FINAL RESPONSE
                    |
                    v
                  USER
```

The assistant also integrates external tools, persistent conversation memory, and long-term memory.

## Technology Stack

| Category | Technology |
|---|---|
| Programming Language | Python |
| AI Model | Groq – openai/gpt-oss-120b |
| AI Framework | LangChain |
| Agent Orchestration | LangGraph |
| Web Search | Tavily |
| Vector Database | Chroma |
| Embeddings | HuggingFace Embeddings |
| Conversation Checkpointing | SQLite |
| Structured Output | Pydantic |
| Document Processing | PDF RAG |
| Automated Testing | Pytest |
| Development Environment | VS Code |
| Operating System | Windows 11 |

## Project Structure

```text
PersonalAiAssistant/
│
├── agents/
│   ├── assistant_agent.py
│   ├── research_agent.py
│   ├── supervisor.py
│   └── __init__.py
│
├── data/
│   └── PDF documents
│
├── pdf_db/
│   └── PDF vector database
│
├── vector_db/
│   └── Long-term memory vector database
│
├── main.py
├── supervisor_main.py
├── planner.py
├── rag.py
├── memory.py
├── tools.py
├── error_handler.py
│
├── test_error_handler.py
├── test_planner.py
├── test_tools.py
├── test_research_agent.py
├── test_research_agent_unit.py
├── test_assistant_agent.py
├── test_supervisor.py
│
├── requirements.txt
├── .gitignore
├── .env
└── README.md
```

## Installation and Setup

### 1. Clone the Repository

```bash
git clone https://github.com/nagapradeep484-sketch/PersonalAIAssistant.git
cd PersonalAiAssistant
```

Replace the repository URL with your actual GitHub repository URL.

### 2. Create a Virtual Environment

```bash
python -m venv venv
```

Activate it on Windows PowerShell:

```powershell
.\venv\Scripts\Activate.ps1
```

### 3. Install Dependencies

```bash
python -m pip install -r requirements.txt
```

### 4. Configure Environment Variables

Create a `.env` file in the project root.

Add your API keys:

```env
GROQ_API_KEY=your_groq_api_key
TAVILY_API_KEY=your_tavily_api_key
```

Keep your API keys private. Never upload your `.env` file to GitHub.

### 5. Run the Application

To start the Supervisor-based Personal AI Assistant:

```powershell
python supervisor_main.py
```

The application provides four specialized agents:

- Assistant Agent
- Research Agent
- Planning Agent
- PDF RAG Agent

Type `exit` to stop the application.

The original assistant interface can also be started using:

```powershell
python main.py
```

## Available Tools

| Tool | Description |
|---|---|
| Calculator | Performs mathematical calculations |
| Date and Time | Retrieves current system date and time |
| Web Search | Searches the internet using Tavily |
| PDF Search | Retrieves information from uploaded PDFs |
| Execution Planning | Generates structured execution plans |

## Agent Responsibilities

### 1. Supervisor Agent

The Supervisor Agent acts as the central decision-making component.

It uses structured output with Pydantic to select the appropriate agent:

- Assistant
- Research
- Planner
- RAG

### 2. Assistant Agent

Handles general user requests and integrates tools with conversation memory.

It uses LangGraph and SQLite checkpointing to maintain conversation history through thread IDs.

### 3. Research Agent

Uses Tavily Search to retrieve relevant web information and Groq to generate organized research reports.

### 4. Planning Agent

Converts user goals into structured tasks.

Each task contains:

- Task ID
- Title
- Description
- Priority
- Dependencies
- Expected Result

Pydantic validation checks task IDs and dependency order.

### 5. PDF RAG Agent

Uses document retrieval and vector similarity search to answer questions based on uploaded PDF documents.

## Automated Testing

The project uses pytest for automated testing.

Install pytest if it is not already installed:

```powershell
python -m pip install pytest
```

Run all discovered tests:

```powershell
python -m pytest -v
```

Run individual test files:

```powershell
python -m pytest test_error_handler.py -v

python -m pytest test_planner.py -v

python -m pytest test_tools.py -v

python -m pytest test_research_agent_unit.py -v

python -m pytest test_assistant_agent.py -v

python -m pytest test_supervisor.py -v
```

Mocking is used in unit tests to simulate external services and avoid unnecessary API calls.

## Future Improvements

- Add a graphical user interface.
- Implement voice-based interaction.
- Improve agent collaboration and task execution.
- Add more advanced memory retrieval.
- Implement additional automated integration tests.
- Add deployment support.
- Improve security and API key management.

## Project Status

Core agent integration, supervisor routing, conversation memory, error handling, logging and monitoring, and initial automated testing have been implemented.

The project is under continuous development.

## Author

**Personal AI Assistant – Agentic AI Project**

Developed using Python, LangChain, LangGraph, and Groq.

---

*An intelligent multi-agent assistant designed to understand requests