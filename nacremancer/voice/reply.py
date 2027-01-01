"""One spoken reply: LLM stream -> guarded sentences -> TTS -> playback.

Generation and TTS stay decoupled by queues, playback is owned by a shared
:class:`PlaybackWorker`, and the synthesizer runs on its own thread.
:meth:`Speaker.speak` returns as soon as the LLM stream ends (the text is
complete and safe to persist), while feeling-tagging, TTS and playback continue
in the background. That lets the next turn and the notice worker start without
waiting for the audio to finish.

Kept free of nacremancer/session/memory/relationship imports: the caller passes the prompt
messages and the scene description, and gets the un-tagged reply text back.
"""

from __future__ import annotations

import logging
import queue
import threading
import time
from collections.abc import Callable

from fishaudio import FishAudio, WebSocketOptions

from nacremancer.language.language import stream_sentences
from nacremancer.language.llm import stream_tokens
from nacremancer.language.output_guard import (
    guard_sentence,
    iter_without_context_blocks,
    strip_actions,
)
from nacremancer.system_one.contracts import Feeling
from nacremancer.system_one.feel import analyze
from nacremancer.timing import stamp as _stamp
from nacremancer.voice.fish_audio.stream import (
    REFERENCE_ID,
    TTS_MODEL,
    stream_with_retry,
)
from nacremancer.voice.playback import PlaybackWorker

logger = logging.getLogger(__name__)


def tag_formatting(feeling: Feeling, text: str) -> str:
    joined_emotions = " and ".join(feeling.emotions)
    tagged = f"[{joined_emotions}][{feeling.delivery}]{text}"
    print(tagged)
    return tagged

# A TTS session can end while text is still queued (the SDK's auto-flush path
# may finish a session after the first sentence, or the ws can drop after
# audio started). Reopen a session and keep reading the same queue.
MAX_TTS_RESUMES = 4


def _noop() -> None:
    pass


class Speaker:
    """Synthesizes and plays replies; one instance lives across turns.

    The FishAudio client is not safe for concurrent streams, so synthesizers
    take turns via an instance lock; generation and playback still overlap with
    the serialized TTS. ``on_generate_start`` / ``on_generate_end`` bracket the
    LLM stream so the notice worker can yield while the chat model is busy.
    """

    def __init__(
        self,
        *,
        playback: PlaybackWorker,
        client: FishAudio,
        on_generate_start: Callable[[], None] | None = None,
        on_generate_end: Callable[[], None] | None = None,
        max_resumes: int = MAX_TTS_RESUMES,
    ) -> None:
        self._playback = playback
        self._client = client
        self._on_generate_start = on_generate_start or _noop
        self._on_generate_end = on_generate_end or _noop
        self._tts_lock = threading.Lock()
        self._max_resumes = max_resumes

    def close(self) -> None:
        """Stop the playback worker after the turns already queued have played."""
        self._playback.close()

    def speak(self, messages: list[dict], scene: str) -> str:
        """Generate the reply and start speaking it in the background.

        Returns the un-tagged reply text for history.
        """
        text_q: queue.Queue[str | None] = queue.Queue()
        producer_done = threading.Event()
        texts: list[str] = []
        t0 = time.perf_counter()

        def stamp(label: str) -> None:
            _stamp(label, since=t0)

        # Register this reply before its synthesizer starts so replies play in
        # turn order even when a later reply generates faster.
        audio_q = self._playback.open_turn(
            on_first=lambda: stamp("first_chunk_played"),
            on_done=lambda: stamp("playback_finished"),
        )

        def produce() -> None:
            """LLM stream -> guarded sentences on ``text_q`` (text only, no TTS)."""
            first_sentence = True
            # Tell the notice worker the chat model is busy so it yields.
            self._on_generate_start()

            try:
                for sentence in stream_sentences(
                    iter_without_context_blocks(stream_tokens(messages))
                ):
                    logger.debug("sentence | %r", sentence)
                    if first_sentence:
                        stamp("first_sentence_ready")
                        first_sentence = False

                    raw_said = strip_actions(sentence)
                    verdict = guard_sentence(sentence)

                    # 输出守卫：纯标点/符号/无语言内容的退化片段既不进历史也不送
                    # TTS。原始片段用 repr 记录，便于事后排查模型退化。
                    if verdict.kind == "reject":
                        logger.debug("guard | rejected degenerate output: %r", sentence)
                        continue

                    if verdict.kind == "silent":
                        texts.append(verdict.text)
                        continue

                    # 句尾退化片段（如 line-248 的长英文+Unicode 崩塌）整体能过比例
                    # 检查，这里把尾部垃圾切掉，只保留有效前缀。原始与清理后结果
                    # 都记录，便于排查。
                    if verdict.text != sentence or verdict.said != raw_said:
                        logger.debug(
                            "guard | sanitized original=%r kept=%r",
                            sentence,
                            verdict.text,
                        )

                    texts.append(verdict.text)
                    if verdict.said:
                        # Feeling-tagging happens on the synthesizer side, so this
                        # thread ends as soon as the LLM stream does.
                        text_q.put(verdict.said)

            finally:
                # Set before the sentinel: a consumer that has read ``None`` must
                # never observe producer_done unset (that would trigger a pointless
                # resume whose iterator then blocks forever).
                producer_done.set()
                text_q.put(None)
                self._on_generate_end()

        def synthesize() -> None:
            # 同一 FishAudio client 不能并发跑多条流，所以每轮合成串行；生成与播放
            # 仍与之重叠（合成在后台线程，speak 不等它）。
            with self._tts_lock:
                _synthesize()

        def _synthesize() -> None:
            # 单条 ws 消费 text_q；auto_flush 让句子停顿后自动 flush。
            # 重连时 texts_iter 会重新从同一个 text_q 续读，前半段不会丢。
            first_text = True  # 跨重试共享：只在第一次真正把文本交给 TTS 时打点
            first_analyze = True

            def texts_iter():
                nonlocal first_text, first_analyze
                while (text := text_q.get()) is not None:
                    if first_text:
                        stamp("first_text_yielded_to_tts")
                        first_text = False
                    # Kev 在合成侧打 tag：produce 在 LLM 流结束时即可收尾。
                    analyze_start = time.perf_counter()
                    feeling = analyze(scene=scene, utterance=text)
                    logger.debug(
                        "feel | emotions=%s delivery=%s | %s",
                        feeling.emotions,
                        feeling.delivery,
                        text,
                    )
                    if first_analyze:
                        stamp(
                            f"first_analyze_finished "
                            f"({time.perf_counter() - analyze_start:.3f}s)"
                        )
                        first_analyze = False
                    yield tag_formatting(feeling=feeling, text=text)

            stamp("session_started")
            logger.debug("tts | session started")
            chunks = 0
            first_audio = True
            resumes = 0
            try:
                while True:
                    try:
                        for audio in stream_with_retry(
                            self._client,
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
                    if resumes >= self._max_resumes:
                        logger.warning("tts | resume limit reached; reply truncated")
                        break
                    resumes += 1
                    logger.info("tts | session ended early; resuming (#%d)", resumes)
            finally:
                stamp(f"session_finished (chunks={chunks})")
                logger.debug("tts | session finished | chunks=%d", chunks)
                audio_q.put(None)

        producer = threading.Thread(target=produce, name="produce", daemon=True)
        synthesizer = threading.Thread(
            target=synthesize, name="synthesize", daemon=True
        )
        producer.start()
        synthesizer.start()

        # Return once the text exists; the synthesizer keeps feeding the playback
        # worker in the background so the next turn (and notice) can start now.
        producer.join()
        return "".join(texts).strip()
