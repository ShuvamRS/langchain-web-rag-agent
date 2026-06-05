import os

from dotenv import load_dotenv

load_dotenv()

os.environ.setdefault("USER_AGENT", "langchain-web-rag-agent/1.0")

from langchain_community.document_loaders import WebBaseLoader


def load_website(url: str):
    loader = WebBaseLoader(url)
    docs = loader.load()

    for i, doc in enumerate(docs):
        doc.metadata["source"] = url
        doc.metadata["page"] = i + 1
        doc.metadata["doc_type"] = "website"

    return docs
