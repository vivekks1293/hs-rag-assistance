from sentence_transformers import CrossEncoder

# model = cross_encoder("cross-encoder/ms-marco-MiniLM-L-6-v2")
model = CrossEncoder(
    "cross-encoder/ms-marco-MiniLM-L-6-v2"
)

def rerank_chunks(question, chunks, top_k = 5):
    pairs = []
    # print(f"mainchunks: {len(chunks)}")
    for chunk in chunks:
        pairs.append([
            question,
            chunk["content"]
        ])

    scores = model.predict(pairs)

    reranked_chunks = []

    # print(f"chunks: {chunks}")
    
    for chunk, score in zip(chunks, scores):
        chunk["rerank_score"] = float(score)
        reranked_chunks.append(chunk)

    reranked_chunks.sort(
        key=lambda x: x["rerank_score"],
        reverse=True
    )

    return reranked_chunks[:top_k]