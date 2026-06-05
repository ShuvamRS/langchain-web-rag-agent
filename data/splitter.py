from langchain_text_splitters import RecursiveCharacterTextSplitter
from config.settings import AppConfig


def split_documents(documents):
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=AppConfig.CHUNK_SIZE,
        chunk_overlap=AppConfig.CHUNK_OVERLAP,
    )
    
    return text_splitter.split_documents(documents)