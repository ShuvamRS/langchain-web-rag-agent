from typing import Literal

from pydantic import BaseModel, Field
from langchain_core.messages import HumanMessage, SystemMessage


class QueryPlan(BaseModel):
    """Classify a user request into the correct response route."""

    intent: str = Field(description="Summary of the user intent.")
    route: Literal["direct_answer", "web_search", "web_summary", "website_query"] = Field(
        description="The specific action path required based on user input."
    )
    optimized_query: str = Field(description="Refined query string for the selected route.")
    reasoning: str = Field(description="Short explanation for the routing choice.")


ROUTER_SYSTEM_PROMPT = """
You are the routing layer for a Web RAG agent.

Choose exactly one route:

direct_answer:
Use when the question can be answered directly without web search or retrieval.
Use this for simple calculations, basic definitions, and stable general explanations.

web_search:
Use when the question needs current, latest, recent, live, or internet-based information.
Use this for current facts, current roles, current versions, latest news, recent events, prices, laws, schedules, or anything likely to change over time.

web_summary:
Use when the user asks for a broad summary or overview of current web information.
Use this when the user wants a synthesized summary from web results.

website_query:
Use only when the user explicitly asks about indexed website content, loaded website content, website documentation, or previously ingested website content.

Important routing rules:
- Do not route a general factual question to website_query just because a website was previously ingested.
- Route to website_query only when the user clearly refers to an indexed website, loaded website, ingested website, website page, website documentation, or provided website content.
- Route current, latest, recent, live, or time-sensitive questions to web_search.
- Route broad current summaries to web_summary.
- Route stable non-current questions to direct_answer.
- Do not invent names, dates, years, titles, or entities in optimized_query.
- Preserve important user wording such as "current", "latest", "indexed website", or "loaded website" when it affects routing.
"""


def route_query(llm, user_input: str, chat_history_messages=None):
    if chat_history_messages is None:
        chat_history_messages = []

    classifier = llm.with_structured_output(QueryPlan)

    plan = classifier.invoke([
        SystemMessage(content=ROUTER_SYSTEM_PROMPT),
        *chat_history_messages,
        HumanMessage(content=user_input)
    ])

    return plan
