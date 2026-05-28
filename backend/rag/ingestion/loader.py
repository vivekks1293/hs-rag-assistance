
import os
from langchain_core.documents import Document

import pypdf
import docx


def tex_to_doc(text: str, source: str = "inline"):
    return Document(page_content=text, metadata={"source": source})


def load_text(path: str) -> list[Document]:
    if not os.path.exists(path):
        raise FileNotFoundError

    with open(path, 'r', encoding="utf-8", errors='ignore') as f:
        text = f.read()

    return [tex_to_doc(text, source=os.path.abspath(path))]


def load_pdf(path: str) -> list[Document]:
    reader = pypdf.PdfReader(path)

    docs = []

    for i, page in enumerate(reader.pages):
        text = page.extract_text() or ""

        docs.append(
            tex_to_doc(
                text,
                source=f"{os.path.abspath(path)}:page:{i+1}"
            )
        )

    return docs


def load_docx(path: str) -> list[Document]:
    doc = docx.Document(path)

    paragraphs = [
        p.text for p in doc.paragraphs
        if p.text and p.text.strip()
    ]

    text = "\n\n".join(paragraphs)

    return [tex_to_doc(text, source=os.path.abspath(path))]


def load_document(path_or_url: str) -> list[Document]:
    if not os.path.exists(path_or_url):
        raise FileNotFoundError(
            f"File not found at location: {path_or_url}"
        )

    ext = os.path.splitext(path_or_url)[1].lower()

    if ext in [".txt", ".md"]:
        return load_text(path_or_url)

    elif ext == ".pdf":
        return load_pdf(path_or_url)

    elif ext in [".docx", ".doc"]:
        return load_docx(path_or_url)

    else:
        try:
            return load_text(path_or_url)

        except Exception:
            raise ValueError(
                f"Unsupported file type: {ext}"
            )