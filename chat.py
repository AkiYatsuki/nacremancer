import logging
import os
import queue
import re
import sys
import threading
import time
from datetime import datetime

import ollama
from fishaudio import FishAudio, WebSocketOptions

from brain.language.language import stream_sentences
from brain.language.llm import stream_tokens
from brain.language.output_guard import (
    classify,
    iter_without_context_blocks,
    sanitize,
)
from brain.memory import Memory
from brain.memory.context import inject_recall
from brain.system_one.feel import analyze
from brain.system_one.notice import Context, notice
from config.models import LLM as CHAT_MODEL
from debug_log import configure as configure_debug
from relationship import Relationship
from relationship.render import (
    ensure_identity,
    ensure_record_after_interaction,
    inject_relationship_context,
    relationship_context,
    run_session_boundary,
)
from session.opening import build_opening_seed, load_persona
from session.scene import SceneContext
from session.session import Session
from session.summary import summarize_session
from timing import stamp as _stamp
from voice.api.stream import REFERENCE_ID, TTS_MODEL, Player
from voice.fish_audio.stream import stream_with_retry
from voice.fish_audio.tag_formatting import tag_formatting

# 时间线输出由 timing.py 统一控制：默认静默，export ANI_TIMING=1 打开。
# 结构化 trace 由 debug_log.py 控制：export ANI_DEBUG=1，写 logs/ 而非 stdout。

# Fixed name so a direct ``python chat.py`` run logs as "chat", not "__main__".
logger = logging.getLogger("chat")

# A TTS session can end while text is still queued (the SDK's auto-flush path
# may finish a session after the first sentence, or the ws can drop after
# audio started). Reopen a session and keep reading the same queue.
MAX_TTS_RESUMES = 4

ani_persona = load_persona()

# analyze() 需要一个场景描述来判定情绪；这里给一句最小的情境。
SCENE = "You are Ani, a 22-year-old goth woman, talking with the user"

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

# Memory is best-effort: chat keeps working if the store is unavailable.
# Writes are driven by the companion cycle; chat only reads on each turn.
try:
    memory = Memory()
except Exception:  # memory is best-effort
    logger.debug("memory unavailable; continuing without recall", exc_info=True)
    memory = None

# Relationship is best-effort too: chat keeps working if the domain store is
# unavailable. Subjects are created at startup, but the durable record is only
# created after the first real user input (§8.1). No MCP or model tool calls.
OWNER_SUBJECT_ID = "subj_ani"
USER_SUBJECT_ID = "subj_user"
USER_CHANNEL_ALIAS = "local"

# Session-continuity entries live in memory under these topics. Writing one per
# session is append-only; recall picks the latest by ``happened_at``.
SESSION_SCENE_TOPIC = "session_scene"
SESSION_SUMMARY_TOPIC = "session_summary"


def _recall_session(topic: str) -> str | None:
    """Latest continuity entry for ``topic``, or ``None`` when there is none."""
    if memory is None:
        return None
    try:
        entries = memory.recall("", limit=1, with_whom=USER_SUBJECT_ID, topic=topic)
    except Exception:  # continuity is best-effort
        logger.debug("session continuity recall failed", exc_info=True)
        return None
    if not entries:
        return None
    text = entries[0].content.strip()
    return text or None


previous_scene = _recall_session(SESSION_SCENE_TOPIC)
previous_summary = _recall_session(SESSION_SUMMARY_TOPIC)
logger.debug("continuity | scene=%r summary=%r", previous_scene, previous_summary)

session = Session(
    seed=build_opening_seed(
        ani_persona,
        now=now,
        period=period,
        previous_scene=previous_scene,
        previous_summary=previous_summary,
    ),
    # Continue from where the last session left off, so feel/notice start with
    # the same situation the opening prompt describes.
    scene_description=previous_scene or SCENE,
    who=USER_SUBJECT_ID,
)

try:
    relationship = Relationship()
except Exception:  # relationship is best-effort
    logger.debug("relationship store unavailable; continuing without it", exc_info=True)
    relationship = None

if relationship is not None:
    try:
        ensure_identity(
            relationship,
            owner_id=OWNER_SUBJECT_ID,
            target_id=USER_SUBJECT_ID,
            platform=USER_CHANNEL_ALIAS,
            external_id=USER_SUBJECT_ID,
        )
    except Exception:  # subject setup is best-effort
        logger.debug("relationship subject setup failed", exc_info=True)


def _prompt_with_recall(messages: list[dict], query: str) -> list[dict]:
    """Inject memories relevant to the current user turn."""
    if memory is None:
        return messages
    try:
        return inject_recall(messages, memory.recall(query))
    except Exception:  # recall is best-effort
        logger.debug("recall injection failed", exc_info=True)
        return messages


def _with_relationship_context(messages: list[dict]) -> list[dict]:
    """Attach the current relationship state as a non-authoritative instruction."""
    if relationship is None:
        return messages
    try:
        return inject_relationship_context(
            messages,
            relationship_context(
                relationship,
                target_id=USER_SUBJECT_ID,
                owner_id=OWNER_SUBJECT_ID,
            ),
        )
    except Exception:  # context injection is best-effort
        logger.debug("relationship context injection failed", exc_info=True)
        return messages


def _turns() -> int:
    """Completed user turns, read safely from the scene snapshot."""
    return int((session.scene().context or {}).get("turns", 0))


def _notice_context() -> Context:
    """Notice inputs for this turn, plus the previous state it compares against."""
    previous: dict[str, str] = {"scene": session.scene().description}
    if relationship is not None:
        try:
            previous["relationship"] = relationship_context(
                relationship,
                target_id=USER_SUBJECT_ID,
                owner_id=OWNER_SUBJECT_ID,
            )
        except Exception:  # context render is best-effort
            logger.debug("relationship context unavailable for notice", exc_info=True)
    return Context.from_session(session, previous=previous)


client = FishAudio()

# 预热对话模型，避免第一条回复卡在 ~18s 冷启动
ollama.chat(
    model=CHAT_MODEL,
    messages=[{"role": "user", "content": "hi"}],
    options={"num_predict": 1},
    keep_alive="30m",
)


def speak(msgs, scene: SceneContext) -> str:
    """三段解耦的流水线，各段用队列缓冲，互不阻塞。

    1. 生成 + 打 tag  -> text_q   （tag 后的句子就是缓冲）
    2. TTS 合成        -> audio_q  （单条连续 ws，音频连续；独立线程）
    3. 播放（主线程）  -> ffplay   （只从 audio_q 取音频，独立进程）

    返回给 history 的是未打 tag 的纯文本。
    """
    text_q: queue.Queue[str | None] = queue.Queue()
    audio_q: queue.Queue[bytes | None] = queue.Queue()
    producer_done = threading.Event()
    texts: list[str] = []
    t0 = time.perf_counter()

    def stamp(label: str) -> None:
        _stamp(label, since=t0)

    def produce() -> None:
        first_sentence = True
        first_analyze = True

        try:
            for sentence in stream_sentences(
                iter_without_context_blocks(stream_tokens(msgs))
            ):
                logger.debug("sentence | %r", sentence)
                # 1. Rocinante 生成出第一句完整句子
                if first_sentence:
                    stamp("first_sentence_ready")
                    first_sentence = False

                said = re.sub(r"\*[^*]*\*", "", sentence).replace("*", "").strip()

                # 输出守卫：纯标点/符号/无语言内容的退化片段既不进历史也不送
                # TTS。原始片段用 repr 记录，便于事后排查模型退化。
                decision = classify(sentence, said)
                if decision == "reject":
                    logger.debug("guard | rejected degenerate output: %r", sentence)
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
                    logger.debug(
                        "guard | sanitized original=%r kept=%r",
                        sentence,
                        clean_sentence,
                    )

                texts.append(clean_sentence)
                if not clean_said:
                    continue

                # 2. Kev 开始分析第一句
                analyze_start = time.perf_counter()

                feeling = analyze(scene=scene.description, utterance=clean_said)
                logger.debug(
                    "feel | emotions=%s delivery=%s | %s",
                    feeling.emotions,
                    feeling.delivery,
                    clean_said,
                )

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
            # Set before the sentinel: a consumer that has read ``None`` must
            # never observe producer_done unset (that would trigger a pointless
            # resume whose iterator then blocks forever).
            producer_done.set()
            text_q.put(None)

    def synthesize() -> None:
        # 单条 ws 消费 text_q；auto_flush 让句子停顿后自动 flush。
        # 重连时 texts_iter 会重新从同一个 text_q 续读，前半段不会丢。
        first_text = True  # 跨重试共享：只在第一次真正把文本交给 TTS 时打点

        def texts_iter():
            nonlocal first_text
            while (text := text_q.get()) is not None:
                if first_text:
                    stamp("first_text_yielded_to_tts")
                    first_text = False
                yield text

        stamp("session_started")
        logger.debug("tts | session started")
        chunks = 0
        first_audio = True
        resumes = 0
        try:
            while True:
                try:
                    for audio in stream_with_retry(
                        client,
                        texts_iter,
                        reference_id=REFERENCE_ID,
                        model=TTS_MODEL,
                        latency="balanced",
                        # One continuous mp3 for the whole reply. Since SDK
                        # 1.11 the default auto_flush sends a FlushEvent per
                        # sentence, so the server emits a separate mp3 segment
                        # per sentence; a single ffplay stops at the first
                        # segment's end marker and the rest is silent. Off, the
                        # server streams one mp3 across sentences (1.4.0
                        # behaviour).
                        auto_flush=False,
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
                    logger.debug("tts | ws closed: %s: %s", type(exc).__name__, exc)
                    # An error after audio was emitted is not retried by
                    # stream_with_retry; fall through so a resume can still
                    # deliver the remaining sentences.
                    if producer_done.is_set() and text_q.empty():
                        raise

                # The session can end (normally or by error) while text is
                # still unspoken; the SDK's auto-flush path can finish a
                # session after the first sentence. Reopen and keep reading
                # from the same queue so the rest of the reply is still heard.
                if producer_done.is_set() and text_q.empty():
                    break
                if resumes >= MAX_TTS_RESUMES:
                    logger.warning("tts | resume limit reached; reply truncated")
                    break
                resumes += 1
                logger.info("tts | session ended early; resuming (#%d)", resumes)
        finally:
            stamp(f"session_finished (chunks={chunks})")
            logger.debug("tts | session finished | chunks=%d", chunks)
            audio_q.put(None)

    producer = threading.Thread(target=produce, daemon=True)
    synthesizer = threading.Thread(target=synthesize, daemon=True)
    producer.start()
    synthesizer.start()

    # 播放段跑在主线程：只消费音频缓冲，不等生成/合成。
    # 一次回复 = 一个 ffplay（Speech Session）；新 ffplay 才能吃新一段 mp3，
    # 复用上一轮的 ffplay 会卡在上一段 mp3 的结束标记上而不再出声。
    player = Player()
    dump_path = os.environ.get("ANI_AUDIO_DUMP")
    dump_file = open(dump_path, "wb") if dump_path else None
    total_bytes = 0
    try:
        first_play = True
        while (audio := audio_q.get()) is not None:
            if first_play:
                stamp("first_chunk_played")
                first_play = False
            total_bytes += len(audio)
            if dump_file is not None:
                dump_file.write(audio)
            player.write(audio)
    finally:
        player.close()
        if dump_file is not None:
            dump_file.close()
        logger.debug("tts | played %d bytes", total_bytes)

    producer.join()
    synthesizer.join()
    return "".join(texts).strip()


def respond(user_input: str) -> None:
    """Build the prompt for one turn, speak the reply, and persist it."""
    logger.debug("turn %d | user=%r", _turns() + 1, user_input)
    session.trim()
    session.add_user(user_input)

    # First real input is the meaningful direct interaction (§8.1).
    if relationship is not None:
        try:
            ensure_record_after_interaction(
                relationship,
                owner_id=OWNER_SUBJECT_ID,
                target_id=USER_SUBJECT_ID,
            )
        except Exception:  # record creation is best-effort
            logger.debug("relationship record creation failed", exc_info=True)

    print("Ani:", flush=True)
    prompt = _with_relationship_context(
        _prompt_with_recall(session.messages, user_input)
    )
    logger.debug("prompt | messages=%d", len(prompt))
    reply = speak(prompt, session.scene())
    session.add_assistant(reply)
    logger.debug("reply | %s", reply)


def _update_states() -> None:
    """Let system one decide which states (memory/session/relationship) to write."""
    logger.debug("notice | start")
    try:
        notice(
            _notice_context(),
            memory=memory,
            session=session,
            relationship=relationship,
            target_id=USER_SUBJECT_ID,
            owner_id=OWNER_SUBJECT_ID,
        )
    except Exception:  # notice is best-effort; never break the loop
        logger.debug("notice stage failed", exc_info=True)
    else:
        logger.debug("notice | done | scene=%r", session.scene().description)


def companion_loop() -> None:
    """Reply to each user turn, then let notice update the states."""
    while True:
        try:
            user_input = input("You: ")
        except EOFError:
            break
        respond(user_input)
        _update_states()


def _save_session_continuity() -> None:
    """Persist the last scene and a summary for the next session's opening."""
    if memory is None or _turns() == 0:
        return

    scene = (session.scene().description or "").strip()
    if scene:
        try:
            memory.remember(
                scene,
                topic=SESSION_SCENE_TOPIC,
                keywords=("scene",),
                with_whom=USER_SUBJECT_ID,
            )
        except Exception:  # continuity is best-effort
            logger.debug("last scene write failed", exc_info=True)

    # Drop the persona/runtime seed: only the real dialogue is summarized.
    summary = summarize_session(session.transcript[1:])
    if summary:
        try:
            memory.remember(
                summary,
                topic=SESSION_SUMMARY_TOPIC,
                keywords=("session", "summary"),
                with_whom=USER_SUBJECT_ID,
            )
        except Exception:  # continuity is best-effort
            logger.debug("session summary write failed", exc_info=True)


def main() -> None:
    log_path = configure_debug()
    if log_path is not None:
        # stderr, not stdout: the conversation stream stays clean.
        print(f"[debug] trace -> {log_path}", file=sys.stderr, flush=True)
    logger.info(
        "session start | scene=%r who=%s",
        session.scene().description,
        USER_SUBJECT_ID,
    )

    print("Ani:", flush=True)
    session.add_assistant(
        speak(_with_relationship_context(session.messages), session.scene())
    )

    try:
        companion_loop()
    except KeyboardInterrupt:
        pass
    finally:
        logger.info(
            "session end | turns=%d scene=%r",
            _turns(),
            session.scene().description,
        )
        # One dormancy/wake review at the session boundary (§8.2); never per message.
        if relationship is not None:
            try:
                run_session_boundary(
                    relationship,
                    [USER_SUBJECT_ID],
                    owner_id=OWNER_SUBJECT_ID,
                    interacted=True,
                )
            except Exception:  # boundary review is best-effort
                logger.debug("relationship session boundary failed", exc_info=True)
        # Remember how this session ended for the next opening.
        _save_session_continuity()


if __name__ == "__main__":
    main()
