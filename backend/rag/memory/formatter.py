def format_history(history):
    formatted_messages = []
    for message in history:
        role = message["role"].capitalize()
        formatted_messages.append(
            f"{role} : {message['content']}"
        )

    return "\n".join(formatted_messages)