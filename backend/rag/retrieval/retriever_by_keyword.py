from rank_bm25 import BM25Okapi

class BM25Retriever:
    def __init__(self, documents):
        self.documents = documents
        self.chunks_text = [
            doc.page_content
            for doc in documents
        ]
        tokenized_docs = [
            text.split()
            for text in self.chunks_text
        ]

        self.bm25 = BM25Okapi(tokenized_docs)

    def retrieve(self, query, top_k = 5):
        tokenized_query = query.split()
        scores = self.bm25.get_scores(tokenized_query)
        ranked_indices = sorted(
            range(len(scores)),
            key = lambda i: scores[i],
            reverse=True
        )

        top_docs = []

        for idx in ranked_indices[:top_k]:
            top_docs.append({
                "content": self.documents[idx].page_content,
                "metadata": self.documents[idx].metadata,
                "score": float(scores[idx]),
                "retrieval_type": "keyword"
            })

        return top_docs