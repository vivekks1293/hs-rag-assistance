import os
from rag.loader import load_document
from rag.splitter import split_documents
from rag.embedder import add_documents_to_vectorstore
from rag.hashing import generate_document_hash

from rag.metadata_store import(
    document_exists,
    register_document
)

def ingest_document(path: str):

    #load document
    documents = load_document(path)

    # combine all the doc text
    full_text = "\n".join(
        doc.page_content
        for doc in documents
    )

    # generate doc hash
    document_hash = generate_document_hash(full_text)

    # dublicate checks
    if document_exists(document_hash):
        return {
            "status": "skipped",
            "reason": "dublicate doc",
            "path": path
        }
    
    #create doc chunks
    chunks = split_documents(documents)

    # doc to chunks to vector

    add_documents_to_vectorstore(chunks)

    #register metadata

    register_document(
        document_name=os.path.basename(path),
        document_hash=document_hash,
        chunk_count=len(chunks) 
    )

    print("Document indexed successfully")

    return {
        "status": "success",
        "documents_loaded": len(documents),
        "chunks_created": len(chunks),
        "path": path
    }


    
