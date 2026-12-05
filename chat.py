import queue
import re
import threading
import time
from datetime import datetime
from pathlib import Path

import ollama
from fishaudio import FishAudio, WebSocketOptions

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
SCENE = "Ani, a 22-year-old goth girlfriend, talking with her boyfriend. "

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

# 预热对话模型，避免第一条回复卡在 ~18s 冷启动
ollama.chat(
    model=CHAT_MODEL,
    messages=[{"role": "user", "content": "hi"}],
    options={"num_predict": 1},
    keep_alive="30m",
)


def speak(msgs) -> str:
    """三段解耦的流水线，各段用队列缓冲，互不阻塞。

    1. 生成 + 打 tag  -> text_q   （tag 后的句子就是缓冲）
    2. TTS 合成        -> audio_q  （单条连续 ws，音频连续；独立线程）
    3. 播放（主线程）  -> ffplay   （只从 audio_q 取音频，独立进程）

    返回给 history 的是未打 tag 的纯文本。
    """
    text_q: queue.Queue[str | None] = queue.Queue()
    audio_q: queue.Queue[bytes | None] = queue.Queue()
    texts: list[str] = []
    t0 = time.perf_counter()

    def stamp(label: str) -> None:
        print(f"[{time.perf_counter() - t0:7.3f}s] {label}", flush=True)

    def produce() -> None:
        try:
            for sentence in stream_sentences(stream_tokens(msgs)):
                texts.append(sentence)  # history 保留原文（含动作），维持模型风格
                said = re.sub(r"\*[^*]*\*", "", sentence).replace("*", "").strip()
                if not said:
                    continue  # 纯动作句（只剩星号）不送 TTS
                feeling = analyze(scene=SCENE, utterance=said)
                text_q.put(tag_formatting(feeling=feeling, text=said))
        finally:
            text_q.put(None)

    def synthesize() -> None:
        # 单条 ws 消费 text_q；auto_flush 让句子停顿后自动 flush
        first_text = True

        def texts_iter():
            nonlocal first_text
            while (text := text_q.get()) is not None:
                if first_text:
                    stamp("first_text_sent")
                    first_text = False
                yield text

        stamp("session_started")
        chunks = 0
        first_audio = True
        try:
            for audio in client.tts.stream_websocket(
                texts_iter(),
                reference_id=REFERENCE_ID,
                model=TTS_MODEL,
                latency="balanced",
                ws_options=WebSocketOptions(
                    keepalive_ping_interval_seconds=15,
                    keepalive_ping_timeout_seconds=30,
                ),
            ):
                if first_audio:
                    stamp("first_audio")
                    first_audio = False
                chunks += 1
                audio_q.put(audio)
        except Exception as exc:
            stamp(f"ws_closed: {type(exc).__name__}: {exc}")
            raise
        finally:
            stamp(f"session_finished (chunks={chunks})")
            audio_q.put(None)

    producer = threading.Thread(target=produce, daemon=True)
    synthesizer = threading.Thread(target=synthesize, daemon=True)
    producer.start()
    synthesizer.start()

    # 播放段跑在主线程：只消费音频缓冲，不等生成/合成。
    # 一次回复 = 一个 ffplay（Speech Session）；新 ffplay 才能吃新一段 mp3，
    # 复用上一轮的 ffplay 会卡在上一段 mp3 的结束标记上而不再出声。
    player = Player()
    try:
        first_play = True
        while (audio := audio_q.get()) is not None:
            if first_play:
                stamp("first_chunk_played")
                first_play = False
            player.write(audio)
    finally:
        player.close()

    producer.join()
    synthesizer.join()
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
except KeyboardInterrupt:
    pass
