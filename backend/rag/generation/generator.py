import json
import os
import json
from langchain_openai import ChatOpenAI
from langchain.prompts import ChatPromptTemplate
from rag.retrieval.retreiver import (retrieve_documents, run_retrieval_pipeline)
from rag.memory.memory_manager import (
    add_message, get_history
)
from rag.memory.formatter import(
    format_history
)


BASE_DIR = os.path.dirname(os.path.abspath(__file__))

CONFIG_PATH = os.path.join(
    BASE_DIR,
    "..",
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

GENERAL_CHAT_KEYWORDS = [
    "hi",
    "hello",
    "hey",
    "how are you",
    "thanks",
    "thank you",
    "good morning",
    "good evening",
    "who are you"
]

prompt_template = ChatPromptTemplate.from_template("""
You are a helpful AI document assistant.

Use the provided context to answer the user's question accurately.

You may also use conversation history if the current question
depends on previous discussion.

Prefer answers grounded in uploaded document context.

If relevant context is not available,
politely say that you could not find enough relevant
information from uploaded documents.

Conversation History:
{formatted_history}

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

def generate_response(query: str, session_id: str):
    history = get_history(session_id)
    formatted_history = format_history(history)
    result = run_retrieval_pipeline(query)
    lower_query = query.lower()
    is_general_chat = any(
        keyword in lower_query
        for keyword in GENERAL_CHAT_KEYWORDS
    )
    print(result)
    if result.get("status") == 0:
        return generate_response_for_no_context(is_general_chat, session_id, query)
    
    prompt = prompt_template.invoke(
        {
            "context": result['context'],
            "question": query,
            "formatted_history": formatted_history
        }
    )

    response = llm.invoke(prompt)
    add_message(session_id, "user", query)
    add_message(session_id, "assistant", response.content)
    return {
    "answer": response.content,
    "sources": list(
        set(
            doc["metadata"]["source"]
            for doc in result["chunks"]
            )
        )
    }


def generate_response_for_no_context(is_general_chat, session_id, query):
    if is_general_chat:
        response_text = (
            "Hello! I'm your document assistant.\n\n"
            "You can ask questions related to your "
            "uploaded documents, and I'll answer "
            "using retrieved context whenever possible."
        )

    else:
        response_text = (
            "I could not find relevant information "
            "from the uploaded documents.\n\n"
            "Try asking questions related to the "
            "uploaded context for better assistance."
        )

    add_message(session_id, 'user', query)
    add_message(session_id, 'assitant', response_text)

    return {
        "answer": response_text,
        "sources": []
    }