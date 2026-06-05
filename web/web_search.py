from langchain.agents import create_agent
from langchain_openai import ChatOpenAI
from langchain_core.messages import HumanMessage

from web.web_api import tavily_search


# set up LLM
llm = ChatOpenAI(model="gpt-4o-mini")


# Define the system prompt
system_prompt = """You are a web search assistant.

When this route is selected, use the web search tool before answering.

Do not answer current or recent information from memory.
Do not invent dates, names, titles, or sources.
Base the answer on search results.
Include source links when available.
Keep the answer concise and factual.
"""


agent = create_agent(
    model = llm,
    tools = [tavily_search],
    system_prompt = system_prompt
)


def ask_user(user_input: str):
    msg = agent.invoke(
        {"messages": HumanMessage(user_input)}
    )
    return msg['messages'][-1].content


web_search_answer = ask_user
