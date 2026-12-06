"""Pure conversation-history helpers.

Kept free of I/O and module-level side effects so the history invariant can be
unit-tested without importing ``chat.py`` (which starts the conversation loop).

Invariant: ``messages[0]`` is the persona/user seed, and roles alternate
user/assistant from there. When an assistant turn produces nothing (all output
rejected by the guard), no assistant message is appended; the next user turn is
merged into the still-open user message instead of creating consecutive user
roles. No assistant content is fabricated.
"""


def trim_history(messages: list[dict], max_messages: int) -> list[dict]:
    """Keep the seed message plus the most recent ``max_messages``, starting at
    an assistant message so role alternation survives the trim."""
    if len(messages) <= max_messages + 1:
        return messages
    tail = messages[-max_messages:]
    while tail and tail[0]["role"] != "assistant":
        tail = tail[1:]
    return [messages[0], *tail]


def maybe_trim_history(
    messages: list[dict], max_messages: int, high_water_messages: int
) -> list[dict]:
    """Batch trimming: only trim once history grows past ``high_water_messages``,
    then fall back to the existing ``max_messages`` retained size (low-water).

    Trimming on every turn once the low-water mark is reached rewrites the
    prompt prefix each time, which defeats Ollama's KV-cache reuse and forces a
    full re-prefill of the conversation. Letting history grow to the high-water
    mark amortizes that cost over several turns.
    """
    if len(messages) <= high_water_messages:
        return messages
    return trim_history(messages, max_messages)


def append_user(messages: list[dict], text: str) -> None:
    """Append a user turn, preserving role alternation.

    If the previous assistant turn produced nothing, the last message is still
    the user's; merge the new input into it (newline-separated) rather than
    emitting two consecutive user messages. The original user text is retained.

    ``messages[0]`` is the persona seed (role ``user``) and is never merged
    into: the first real user input always becomes a separate message.
    """
    if len(messages) > 1 and messages[-1]["role"] == "user":
        messages[-1] = {
            "role": "user",
            "content": f"{messages[-1]['content']}\n{text}",
        }
    else:
        messages.append({"role": "user", "content": text})
