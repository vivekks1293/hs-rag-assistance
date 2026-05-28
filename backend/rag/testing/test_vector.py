from langchain_core.documents import Document

from backend.rag.ingestion.embedder import build_vector_store


docs = [
    Document(
        page_content="RAG improves factual accuracy in LLMs. is a technique that improves LLM responses by retrieving relevant external documents before generating answers.",
        metadata={
            "source": "test"
        }
    )
]


vectorstore = build_vector_store(docs)

print("FAISS vectorstore created successfully!")