from dotenv import load_dotenv

from data.splitter import split_documents
from data.vector_store import create_vectordb
from data.website_loader import load_website


load_dotenv()


def ingest_website(url: str):
    try:
        docs = load_website(url)
        chunks = split_documents(docs)
        create_vectordb(chunks)
        return f"Website indexed successfully. Chunks created: {len(chunks)}"
    except Exception as e:
        return f"Error indexing website: {str(e)}"
