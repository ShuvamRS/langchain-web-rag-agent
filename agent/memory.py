from typing import Dict

from langchain_community.chat_message_histories import ChatMessageHistory
from langchain_core.chat_history import BaseChatMessageHistory
from langgraph.checkpoint.memory import InMemorySaver


chat_store: Dict[str, BaseChatMessageHistory] = {}


def get_memory():
    memory = InMemorySaver()
    return memory


def get_session_history(session_id: str) -> BaseChatMessageHistory:
    if session_id not in chat_store:
        chat_store[session_id] = ChatMessageHistory()

    return chat_store[session_id]
