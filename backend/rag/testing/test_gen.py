from backend.rag.generation.generator import generate_response


query = "What to know about henry schein"


response = generate_response(query)


print("\nAnswer:\n")

print(response["answer"])


print("\nSources:\n")

for source in response["sources"]:
    print(source)