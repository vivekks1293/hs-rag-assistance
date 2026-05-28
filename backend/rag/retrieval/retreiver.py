import os

from dotenv import load_dotenv

from langchain_openai import OpenAIEmbeddings
from langchain_community.vectorstores import FAISS
import time
from rag.retrieval.retriever_by_keyword import BM25Retriever
from rag.retrieval.reranker import rerank_chunks


SIMILARITY_THRESHOLD = 1.2
TOP_K = 5

# Load environment variables
load_dotenv()


VECTORSTORE_PATH = "vectorstore/faiss_index"


def load_vectorstore():

    api_key = os.getenv("OPENAI_API_KEY")

    if not api_key:
        raise ValueError(
            "OPENAI_API_KEY not found"
        )

    embeddings = OpenAIEmbeddings(
        model="text-embedding-3-small",
        api_key=api_key
    )

    vectorstore = FAISS.load_local(
        VECTORSTORE_PATH,
        embeddings,
        allow_dangerous_deserialization=True
    )

    return vectorstore


def get_retriever(k: int = 4):

    vectorstore = load_vectorstore()

    retriever = vectorstore.as_retriever(
        search_kwargs={
            "k": k
        }
    )

    return retriever


def run_retrieval_pipeline(question: str, TOP_k: int = 5):
    start_time = time.time()

    vector_store = load_vectorstore()

    result_similarity_search = retreive_simlarity_search(question, TOP_k)
    result_keyword_search = retreive_doc_by_keyword(question, TOP_k)
    
    filtered_chunks_similarity = []

    for doc, score in result_similarity_search:
        if score <= SIMILARITY_THRESHOLD:
            filtered_chunks_similarity.append({
                "content": doc.page_content,
                "metadata": doc.metadata,
                "score": float(score)
            })

    retrieval_time = round(time.time() - start_time, 3)

    if not filtered_chunks_similarity:
        return {
            "status": 0,
            "context": "",
            "chunks": [],
            "retrieval_time": retrieval_time
        }
    
    combined_results = filtered_chunks_similarity + result_keyword_search


    unique_chunks = {}

    for chunk in combined_results:

        content = chunk["content"]

        if content not in unique_chunks:
            unique_chunks[content] = chunk

    final_chunks = list(unique_chunks.values())
    final_chunks = rerank_chunks(question, final_chunks, TOP_k)

    # build final chunks
    context = "\n".join(
        [chunk["content"] for chunk in final_chunks]
    )

    return {
        "status": 1,
        "context": context,
        "chunks": filtered_chunks_similarity,
        "retrieval_time": retrieval_time
    }


def retrieve_documents(
    query: str,
    k: int = 4
):

    retriever = get_retriever(k)

    results = retriever.invoke(query)

    return results

def retreive_doc_by_keyword(question, k):
    vector_store = load_vectorstore()
    all_docs = vector_store.docstore._dict.values()
    all_docs = list(all_docs)
    bm25_retriever = BM25Retriever(all_docs)
    keyword_results = bm25_retriever.retrieve(
        question,
        top_k=k
    )
    return keyword_results

def retreive_simlarity_search(question, k):
    vector_store = load_vectorstore()

    result_similarity_search = vector_store.similarity_search_with_score(
        question,
        k=k
    )

    return result_similarity_search
