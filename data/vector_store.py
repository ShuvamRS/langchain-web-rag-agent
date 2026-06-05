from langchain_chroma import Chroma
from data.embedding import get_embedding_model
from config.settings import AppConfig


def create_vectordb(documents):
    for i, doc in enumerate(documents):
        doc.metadata['chunk_id'] = str(i)

    embedding_model = get_embedding_model()
    vectordb = Chroma.from_documents(
        documents,
        embedding=embedding_model,
        persist_directory=AppConfig.VECTOR_DB_DIR
    )
    
    return vectordb



def load_vectordb():
    embedding_model = get_embedding_model()
    vectordb = Chroma(
        persist_directory=AppConfig.VECTOR_DB_DIR,
        embedding_function=embedding_model
    )
    return vectordb
