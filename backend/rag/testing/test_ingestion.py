from backend.rag.ingestion.ingestion import ingest_document


result = ingest_document(
    "../../docs/rag_healthcare_notes.txt"
)


print("\nINGESTION RESULT:\n")

print(result)