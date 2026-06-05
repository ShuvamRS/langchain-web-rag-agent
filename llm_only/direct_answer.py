from langchain_core.messages import HumanMessage


def direct_answer(llm, user_input: str, chat_history_messages=None):
    """
    Generate a direct LLM response without web search or retrieval.
    """

    if chat_history_messages is None:
        chat_history_messages = []

    response = llm.invoke(
        chat_history_messages + [HumanMessage(content=user_input)]
    )

    return response.content
