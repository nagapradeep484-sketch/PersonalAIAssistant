
from langchain_groq import ChatGroq
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_community.tools.tavily_search import TavilySearchResults

from dotenv import load_dotenv
import os

load_dotenv()


# 1. Initialize LLM
llm = ChatGroq(
    model="openai/gpt-oss-120b",
    temperature=0
)


# 2. Initialize Tavily Search Tool
search_tool = TavilySearchResults(
    max_results=5
)


# 3. Define Research Prompt
research_prompt = ChatPromptTemplate.from_template("""
You are an expert AI Research Agent.

Your responsibility is to research the given topic using web search.

Research Topic:
{topic}

Search Results:
{search_results}

Instructions:
1. Analyze the search results carefully.
2. Extract the most important information.
3. Avoid irrelevant information.
4. Identify important facts and insights.
5. Provide a clear and structured research summary.

Return the result with:
- Topic Overview
- Key Findings
- Important Insights
- Conclusion
""")


# 4. Create Research Chain
research_chain = (
    research_prompt
    | llm
    | StrOutputParser()
)


# 5. Research Agent Function
def research_agent(topic: str):

    print("\n🔍 Research Agent Started...")
    
    search_results = search_tool.invoke({
        "query": topic
    })

    research_result = research_chain.invoke({
        "topic": topic,
        "search_results": search_results
    })

    return research_result
