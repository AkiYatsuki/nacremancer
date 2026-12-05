from datetime import datetime
from pathlib import Path

import ollama
from fishaudio import FishAudio

from brain.language.language import stream_sentences
from brain.language.llm import MODEL as CHAT_MODEL
from brain.language.llm import stream_tokens
from brain.system_one.feel import analyze
from voice.api.stream import REFERENCE_ID, TTS_MODEL, Player
from voice.fish_audio.tag_formatting import tag_formatting

ani_persona = (Path(__file__).parent / "persona" / "persona.md").read_text(
    encoding="utf-8"
)

# analyze() 需要一个场景描述来判定情绪；这里给一句最小的情境。
SCENE = "Ani, a 22-year-old goth girlfriend, talking with her boyfriend late at night."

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
            "The user has arrived. "
            "Initiate a natural conversation."
        ),
    },
]

client = FishAudio()
player = Player()

# 预热对话模型，避免第一条回复卡在 ~18s 冷启动
ollama.chat(
    model=CHAT_MODEL,
    messages=[{"role": "user", "content": "hi"}],
    options={"num_predict": 1},
    keep_alive="30m",
)


def speak(msgs) -> str:
    """逐句交替：生成一句 → 打 tag → 立刻喂 TTS 出声。

    TTS 的 stream_websocket 用后台线程消费这个懒生成器、
    主线程同时收音频；auto_flush 会在句子停顿后自动 flush，
    所以每句一生成完就能马上出声，不用等整段生成完。

    返回给 history 的是未打 tag 的纯文本。
    """
    texts = []

    def tagged_texts():
        for sentence in stream_sentences(stream_tokens(msgs)):
            texts.append(sentence)
            feeling = analyze(scene=SCENE, utterance=sentence)
            yield tag_formatting(feeling=feeling, text=sentence)

    for audio in client.tts.stream_websocket(
        tagged_texts(),
        reference_id=REFERENCE_ID,
        model=TTS_MODEL,
        latency="balanced",
    ):
        player.write(audio)

    return "".join(texts)


try:
    print("Ani:", flush=True)
    reply = speak(messages)
    messages.append({"role": "assistant", "content": reply})

    while True:
        try:
            user_input = input("You: ")
        except EOFError:
            break

        messages.append({"role": "user", "content": user_input})

        print("Ani:", flush=True)
        answer = speak(messages)
        messages.append({"role": "assistant", "content": answer})
finally:
    player.close()
