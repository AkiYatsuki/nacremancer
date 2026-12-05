from datetime import datetime
from pathlib import Path

from fishaudio import FishAudio

from brain.language.language import stream_sentences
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
            "The user has connected. "
            "Initiate a natural conversation."
        ),
    },
]

client = FishAudio()
player = Player()


def speak(msgs) -> str:
    """流式回复逐句经过 feel 打 tag，交给 FishAudio 合成并播放。

    返回给 history 的是未打 tag 的纯文本（避免标签污染后续上下文）。
    """
    spoken: list[str] = []

    def tagged_sentences():
        for sentence in stream_sentences(stream_tokens(msgs)):
            feeling = analyze(scene=SCENE, utterance=sentence)
            spoken.append(sentence)
            yield tag_formatting(feeling=feeling, text=sentence)

    for audio in client.tts.stream_websocket(
        tagged_sentences(),
        reference_id=REFERENCE_ID,
        model=TTS_MODEL,
        latency="balanced",
    ):
        player.write(audio)

    return "".join(spoken)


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
