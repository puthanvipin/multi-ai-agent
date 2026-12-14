from google.adk.agents import Agent
from google.adk.models.google_llm import Gemini
from google.adk.tools import AgentTool, google_search
from google.genai import types

# Retry Configuration
retry_config = types.HttpRetryOptions(
    attempts=5,
    exp_base=7,
    initial_delay=1,
    http_status_codes=[429, 500, 503, 504]
)

research_agent = Agent(
    name="ResearchAgent",

    model=Gemini(
        model="gemini-2.5-flash-lite",
        retry_options=retry_config
    ),

    instruction="""
    You are a specialized research agent.
    Use the google_search tool to find 2-3 relevant facts
    on the user's topic and provide citations.
    """,

    tools=[google_search],

    output_key="research_findings"
)

summarizer_agent = Agent(
    name="SummarizerAgent",

    model=Gemini(
        model="gemini-2.5-flash-lite",
        retry_options=retry_config
    ),

    instruction="""
    Read the provided research findings:
    {research_findings}

    Create a concise summary as a bulleted list
    with 3-5 key points.
    """,

    output_key="final_summary"
)

root_agent = Agent(
    name="ResearchCoordinator",

    model=Gemini(
        model="gemini-2.5-flash-lite",
        retry_options=retry_config
    ),

    instruction="""
    You are a research coordinator.

    Workflow:
    1. Call ResearchAgent.
    2. Get research findings.
    3. Call SummarizerAgent.
    4. Return the final summary.
    """,

    tools=[
        AgentTool(research_agent),
        AgentTool(summarizer_agent)
    ]
)
