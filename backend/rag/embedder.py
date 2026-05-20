import os

from dotenv import load_dotenv

from typing import List

from langchain_core.documents import Document

from langchain_openai import OpenAIEmbeddings

from langchain_community.vectorstores import FAISS

load_dotenv()

def build_vector_store(
        docs: List[Document],
        save_path: str = "vectorstore/faiss_index"
):
    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key:
        raise ValueError(
            "OPENAI_API_KEY not found in environment"
        )
    
    embedding = get_embeddings()

    vectore_store = FAISS.from_documents(
        docs, embedding
    )

    os.makedirs(
        os.path.dirname(save_path),
        exist_ok=True
    )

    vectore_store.save_local(save_path)

    return vectore_store

def get_embeddings():

    api_key = os.getenv("OPENAI_API_KEY")

    if not api_key:
        raise ValueError(
            "OPENAI_API_KEY not found"
        )

    return OpenAIEmbeddings(
        model="text-embedding-3-small",
        api_key=api_key
    )

def add_documents_to_vectorstore(documents, save_path: str = "vectorstore/faiss_index"):
    embeddings = get_embeddings()
    if not os.path.exists(save_path):
        print("creating vector....")
        return build_vector_store(documents, save_path)
    
    print("Loading vector")

    vectorstore = FAISS.load_local(
        save_path, embeddings, allow_dangerous_deserialization=True
    )

    vectorstore.add_documents(documents)
    vectorstore.save_local(save_path)
    print("Vector stored saved successfully")
    return vectorstore

