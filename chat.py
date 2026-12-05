import queue
import re
import threading
import time
from asyncio.tasks import wait_for
from datetime import datetime
from pathlib import Path

import ollama
from fishaudio import FishAudio, WebSocketOptions
from typing_extensions import final

from brain.language.history import append_user
from brain.language.history import trim_history as _trim_history
from brain.language.language import stream_sentences
from brain.language.llm import MODEL as CHAT_MODEL
from brain.language.llm import stream_tokens
from brain.language.output_guard import classify, sanitize
from brain.system_one.feel import analyze
from voice.api.stream import REFERENCE_ID, TTS_MODEL, Player
from voice.fish_audio.tag_formatting import tag_formatting

ani_persona = (Path(__file__).parent / "persona" / "persona.md").read_text(
    encoding="utf-8"
)

# analyze() 需要一个场景描述来判定情绪；这里给一句最小的情境。
SCENE = "You are Ani, a 22-year-old goth girlfriend, talking with her boyfriend. "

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

# 不要用 role=system：这个模型的 chat template 会把 system 块注入到
# 【最后一条】user 消息里，导致每轮的 prompt 前缀都不同、prefix cache 全废，
# 每轮都要把整段 prompt（persona + 历史）重新 prefill（~6-12s）。
# 把 persona 并进第一条 user，前缀就稳定了，后续轮只算新增（~0.2s）。
messages = [
    {
        "role": "user",
        "content": (
            ani_persona
            + "\n\n[Runtime Event: USER_CONNECTED]\n"
            + f"It is now {now:%H:%M}, {period}.\n"
            "The user has connected. "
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
        first_sentence = True
        first_analyze = True

        try:
            for sentence in stream_sentences(stream_tokens(msgs)):
                # 1. Rocinante 生成出第一句完整句子
                if first_sentence:
                    stamp("first_sentence_ready")
                    first_sentence = False

                said = re.sub(r"\*[^*]*\*", "", sentence).replace("*", "").strip()

                # 输出守卫：纯标点/符号/无语言内容的退化片段既不进历史也不送
                # TTS。原始片段用 repr 记录，便于事后排查模型退化。
                decision = classify(sentence, said)
                if decision == "reject":
                    print(
                        f"[guard] rejected degenerate output: {sentence!r}",
                        flush=True,
                    )
                    continue

                if decision == "silent":
                    texts.append(sentence)
                    continue

                # 句尾退化片段（如 line-248 的长英文+Unicode 崩塌）整体能过比例
                # 检查，这里把尾部垃圾切掉，只保留有效前缀。原始与清理后结果
                # 都记录，便于排查。
                clean_sentence = sanitize(sentence)
                clean_said = sanitize(said)
                if clean_sentence != sentence or clean_said != said:
                    print(
                        "[guard] sanitized: "
                        f"original={sentence!r} kept={clean_sentence!r}",
                        flush=True,
                    )

                texts.append(clean_sentence)
                if not clean_said:
                    continue

                # 2. Kev 开始分析第一句
                analyze_start = time.perf_counter()

                feeling = analyze(scene=SCENE, utterance=clean_said)

                # 3. Kev 完成第一次分析
                if first_analyze:
                    stamp(
                        f"first_analyze_finished "
                        f"({time.perf_counter() - analyze_start:.3f}s)"
                    )
                    first_analyze = False

                # 4. 交给 TTS 队列
                text_q.put(tag_formatting(feeling=feeling, text=clean_said))

        finally:
            text_q.put(None)

    def synthesize() -> None:
        # 单条 ws 消费 text_q；auto_flush 让句子停顿后自动 flush
        first_text = True

        def texts_iter():
            nonlocal first_text
            while (text := text_q.get()) is not None:
                if first_text:
                    stamp("first_text_yielded_to_tts")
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


warmup_thread: threading.Thread | None = None


def start_rocinante_warmup() -> None:
    global warmup_thread

    def warmup() -> None:
        try:
            ollama.chat(
                model=CHAT_MODEL,
                messages=[{"role": "user", "content": "hi"}],
                options={"num_predict": 1},
                keep_alive="30m",
            )
            print("[warmup] Rocinante ready", flush=True)
        except Exception as exc:
            print(f"[warmup] failed: {exc}", flush=True)

    warmup_thread = threading.Thread(
        target=warmup,
        name="rocinante-warmup",
        daemon=True,
    )
    warmup_thread.start()


def wait_for_rocinante() -> None:
    if warmup_thread is not None:
        warmup_thread.join()


# 每轮都要把整段 prompt 重新 prefill（~170 tok/s），历史越长首句越慢，
# 所以只保留最近几轮，避免线性增长。
MAX_HISTORY_MESSAGES = 12  # 约 6 轮对话


def trim_history() -> None:
    """保留第一条（含 persona）+ 最近若干条，且保证角色从 assistant 接上。"""
    global messages
    messages = _trim_history(messages, MAX_HISTORY_MESSAGES)


def append_assistant(reply: str) -> None:
    # 空回复不能入历史：会让角色交替断裂（user,user / 空 assistant），
    # 直接导致下一轮 400 或模型"像新会话"。
    if reply.strip():
        messages.append({"role": "assistant", "content": reply})


try:
    print("Ani:", flush=True)
    reply = speak(messages)
    append_assistant(reply)

    start_rocinante_warmup()

    while True:
        try:
            user_input = input("You: ")
        except EOFError:
            break

        # 用户打字, 后台预热
        wait_for_rocinante()

        trim_history()
        append_user(messages, user_input)

        print("Ani:", flush=True)
        answer = speak(messages)
        append_assistant(answer)

        # 为下一轮预热
        start_rocinante_warmup()

except KeyboardInterrupt:
    pass
