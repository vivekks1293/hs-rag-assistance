from rag.memory.session_store import chat_sessions

MAX_HISTORY = 6

def add_message(
        session_id: str,
        role: str,
        content: str
):
    if session_id not in chat_sessions:
        chat_sessions[session_id] = []
    
    chat_sessions[session_id].append({
        "role": role,
        "content": content
    })

    chat_sessions[session_id] = (
        chat_sessions[session_id][-MAX_HISTORY:]
    )

def get_history(session_id: str):
    return chat_sessions.get(session_id, [])

