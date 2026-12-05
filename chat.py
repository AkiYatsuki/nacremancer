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
    """整段先生成，再逐句打 tag，最后统一喂 TTS。

    这样一轮只在开头/结尾各换一次模型（rocinante↔kev），
    不再每句都换模型；而且 TTS 拿到的是完整句子列表，
    音频连续输出，不会中途断流。

    返回给 history 的是未打 tag 的纯文本。
    """
    # 1) 先用对话模型把整段生成完（此阶段只有 rocinante 在跑）
    sentences = list(stream_sentences(stream_tokens(msgs)))

    # 2) 再用 feel 模型逐句打 tag（此阶段只有 kev 在跑，不中途换模型）
    tagged = [
        tag_formatting(feeling=analyze(scene=SCENE, utterance=s), text=s)
        for s in sentences
    ]

    # 3) 文本全部就绪后一次性交给 TTS，连续出音频
    for audio in client.tts.stream_websocket(
        tagged,
        reference_id=REFERENCE_ID,
        model=TTS_MODEL,
        latency="balanced",
    ):
        player.write(audio)

    return "".join(sentences)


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
