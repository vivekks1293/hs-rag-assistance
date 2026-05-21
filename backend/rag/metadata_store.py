import json
import os
from datetime import datetime

METADATA_PATH = 'rag/metadata/indexed_documents.json'

def load_metadata():

    if not os.path.exists(METADATA_PATH):
        return []

    try:
        with open(METADATA_PATH, "r") as f:

            content = f.read().strip()

            if not content:
                return []

            return json.loads(content)

    except Exception:
        return []
    
def save_metadata(metadata):
    with open(METADATA_PATH, 'w') as f:
        json.dump(metadata, f, indent=2)

def document_exists(document_hash: str):
    metadata = load_metadata()
    for doc in metadata:
        if doc['hash'] == document_hash:
            return True
    return False

def register_document(
        document_name: str,
        document_hash: str,
        chunk_count: int
):
    metadata = load_metadata()
    metadata.append({
            "document_name": document_name,
            "hash": document_hash,
            "chunks": chunk_count,
            "indexed_at": str(datetime.utcnow())
        })
    print(metadata)
    save_metadata(metadata)