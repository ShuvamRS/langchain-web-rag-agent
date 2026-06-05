from langchain_core.messages import HumanMessage

from data.vector_store import load_vectordb


def retrieve_website_context(query: str, k: int = 4):
    vectordb = load_vectordb()

    docs = vectordb.similarity_search(
        query,
        k=k,
        filter={"doc_type": "website"}
    )

    results = []

    for doc in docs:
        source = doc.metadata.get("source", "unknown")
        page = doc.metadata.get("page", "unknown")
        chunk_id = doc.metadata.get("chunk_id", "unknown")

        results.append(
            f"Source: {source}, Page: {page}, Chunk ID: {chunk_id}\n"
            f"Content: {doc.page_content}"
        )

    return "\n\n---\n\n".join(results)


def website_query_answer(llm, query: str, chat_history_messages=None):
    if chat_history_messages is None:
        chat_history_messages = []

    context = retrieve_website_context(query)

    if not context.strip():
        return "No indexed website content was found. Please ingest a website before asking website-specific questions."

    prompt = f"""
You are answering a question using indexed website content.

Use only the website context below. The answer does not need to appear word-for-word, but it must be clearly supported by the context.

If the context does not contain enough information to answer, say:
"I could not find this in the indexed website content."

Website context:
{context}

Question:
{query}
"""

    response = llm.invoke(
        chat_history_messages + [HumanMessage(content=prompt)]
    )

    return response.content
