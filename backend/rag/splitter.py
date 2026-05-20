
from typing import List
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_text_splitters import RecursiveCharacterTextSplitter

def split_documents(docs: List[Document], chunk_size: int = 150, chunk_overlap: int = 25) -> List[Document]:
    splitter = RecursiveCharacterTextSplitter(chunk_size = chunk_size, chunk_overlap = chunk_overlap)
    split_doc = []
    for doc in docs:
        text = splitter.split_text(doc.page_content)
        for i, t in enumerate(text):
            meta = dict(doc.metadata) if doc.metadata else {}
            meta.update({"chunk_index": i})
            split_doc.append(Document(page_content = t, metadata = meta))
        
    return split_doc