from datetime import datetime
from pathlib import Path

from ollama import chat

CHAT_MODEL = "my-rocinante"
ani_persona = (Path(__file__).parent / "persona" / "persona.md").read_text(
    encoding="utf-8"
)

# NOTE: 该模型的 chat template 只有在存在 user turn 时才会把 system
# 拼进 [INST]...[/INST]；只发 system 会得到空 prompt，模型退化为续写。
# 所以任何一次调用（包括主动开场）都必须携带一个 user 消息作为事件载体。

now = datetime.now()
hour = now.hour
if hour < 5:
    period = "deep night"
elif hour < 12:
    period = "morning"
elif hour < 18:
    period = "afternoon"
else:
    period = "evening"

messages = [
    {"role": "system", "content": ani_persona},
    {
        "role": "user",
        "content": (
            "[Runtime Event: USER_CONNECTED]\n"
            f"It is now {now:%H:%M}, {period}.\n"
            "The user has connected. "
            "Initiate a natural conversation."
        ),
    },
]


def stream_reply(messages) -> str:
    """流式获取回复：边打印边拼接，返回完整文本。"""
    parts = []
    for chunk in chat(model=CHAT_MODEL, messages=messages, stream=True):
        piece = chunk.message.content or ""
        if piece:
            parts.append(piece)
            print(piece, end="", flush=True)
    print()
    return "".join(parts)


print("Ani: ", end="", flush=True)
init_content = stream_reply(messages)
if not init_content:
    raise ValueError("LLM returned empty greeting")

messages.append({"role": "assistant", "content": init_content})

while True:
    try:
        user_input = input("You: ")
    except EOFError:
        break

    messages.append({"role": "user", "content": user_input})

    print("Ani: ", end="", flush=True)
    answer = stream_reply(messages)
    if not answer:
        raise ValueError("LLM returned empty answer")

    messages.append({"role": "assistant", "content": answer})
