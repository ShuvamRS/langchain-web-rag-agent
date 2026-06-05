from langchain.agents import create_agent
from langchain_core.messages import HumanMessage

from web.web_api import tavily_search
from web.web_search import llm


SUMMARY_SYSTEM_PROMPT = "You are a Summarization Expert. Synthesize web data into actionable insights."


summary_agent = create_agent(
    model=llm,
    tools=[tavily_search],
    system_prompt=SUMMARY_SYSTEM_PROMPT
)


def web_summary_answer(query: str, chat_history_messages=None):
    """
    Generate a web-based summary using search results and an LLM.
    """

    if chat_history_messages is None:
        chat_history_messages = []

    result = summary_agent.invoke({
        "messages": chat_history_messages + [HumanMessage(content=query)]
    })

    return result["messages"][-1].content
