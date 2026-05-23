import json
import os
import json
from langchain_openai import ChatOpenAI
from langchain.prompts import ChatPromptTemplate
from rag.retreiver import (retrieve_documents, run_retrieval_pipeline)


BASE_DIR = os.path.dirname(os.path.abspath(__file__))

CONFIG_PATH = os.path.join(
    BASE_DIR,
    "..",
    "..",
    "config.json"
)

CONFIG_PATH = os.path.abspath(CONFIG_PATH)

with open(CONFIG_PATH, "r") as f:
    config = json.load(f)

llm_config = config["openai"]

MODEL_NAME = llm_config["model"]

TEMPERATURE = llm_config["temperature"]

MAX_TOKENS = llm_config["max_token"]

llm = ChatOpenAI(
    model = MODEL_NAME,
    temperature=TEMPERATURE,
    max_tokens = MAX_TOKENS
)

prompt_template = ChatPromptTemplate.from_template("""
You are a helpful AI assistant.

Use the provided context to answer the question accurately.

If the answer cannot be determined from the context,
say that you could not find enough relevant information.

Context:
{context}

Question:
{question}
""")

def build_context(documents):
    if not documents:
        return "No relevant context found"
    context = "\n\n".join(
        doc.page_content
        for doc in documents
    )
    return context

def generate_response(query: str):
    result = run_retrieval_pipeline(query)
    prompt = prompt_template.invoke(
        {
            "context": result['context'],
            "question": query
        }
    )

    print("\nRETRIEVED CONTEXT:\n")
    print(result['context'])

    response = llm.invoke(prompt)
    print(result)
    return {
    "answer": response.content,
    "sources": list(
        set(
            doc["metadata"]["source"]
            for doc in result["chunks"]
            )
        )
    }