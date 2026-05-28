from backend.rag.retrieval.retreiver import retrieve_documents


query = "What is RAG?"


results = retrieve_documents(query)


print("\nRetrieved Documents:\n")


for i, doc in enumerate(results):

    print("=" * 60)

    print(f"Result {i+1}")

    print("=" * 60)

    print("\nContent:\n")

    print(doc.page_content)

    print("\nMetadata:\n")

    print(doc.metadata)

    print("\n")