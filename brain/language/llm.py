import ollama

MODEL = "my-rocinante"


def stream_tokens(messages):
    """Yield raw text chunks from the model as they arrive."""
    for part in ollama.chat(
        model=MODEL,
        messages=messages,
        stream=True,
        options={"num_predict": 300},
    ):
        text = part.message.content
        if text:
            yield text
