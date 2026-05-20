from loader import load_document
from splitter import split_documents
from embedder import build_vector_store

def ingest_docs(path: str):
    docs = load_document(path)
    chunks = split_documents(docs)
    vectore_store = build_vector_store(chunks)

    return {
    "documents_loaded": len(docs),
    "chunks_created": len(chunks),
    "status": "success"
    }