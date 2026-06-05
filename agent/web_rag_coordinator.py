from dotenv import load_dotenv
from langchain_openai import ChatOpenAI

from decision.router import route_query
from llm_only.direct_answer import direct_answer
from web.web_search import web_search_answer
from web.web_summary import web_summary_answer
from website_query.website_query import website_query_answer
from agent.memory import get_session_history

load_dotenv()


class WebRAGCoordinator:
    """
    This connects:
    User → Agent → Decision → selected route → final answer
    """

    def __init__(self):
        self.llm = ChatOpenAI(model="gpt-4o-mini", temperature=0)

    def run(self, user_input: str, session_id: str = "default"):
        history = get_session_history(session_id)
        chat_history_messages = history.messages

        plan = route_query(
            llm=self.llm,
            user_input=user_input,
            chat_history_messages=chat_history_messages
        )

        print(f"Route: {plan.route}")
        print(f"Optimized query: {plan.optimized_query}")
        print(f"Reasoning: {plan.reasoning}")

        if plan.route == "direct_answer":
            final_output = direct_answer(
                llm=self.llm,
                user_input=user_input,
                chat_history_messages=chat_history_messages
            )

        elif plan.route == "web_search":
            final_output = web_search_answer(plan.optimized_query)

        elif plan.route == "web_summary":
            final_output = web_summary_answer(plan.optimized_query)

        elif plan.route == "website_query":
            final_output = website_query_answer(
                llm=self.llm,
                query=plan.optimized_query,
                chat_history_messages=chat_history_messages
            )

        else:
            final_output = "Unsupported route."

        history.add_user_message(user_input)
        history.add_ai_message(final_output)

        return final_output