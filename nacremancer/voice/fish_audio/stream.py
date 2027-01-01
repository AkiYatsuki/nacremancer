"""Fish Audio TTS 的 WebSocket 建连重试。

stream_websocket 一次回复只开一条长 ws，且连接是惰性建立的（第一次 next()
才 connect）。建连阶段一旦抖动（代理 TLS EOF、网络瞬断），异常会直接抛出，
整轮音频全丢。这里只在「尚未产出任何音频」时重建连接重试；已经流过音频后
的连接断开会照常抛出，不会把半截音频重放。

重试时 text_stream 已经消费的部分不会重放（text_q 是独占队列），因此最多
丢掉建连瞬间队列里的少量句子，但连接能恢复。
"""

import time
from typing import Callable, Generator

from fishaudio import FishAudio

REFERENCE_ID = "98655a12fa944e26b274c535e5e03842"
TTS_MODEL = "s3-pro-free"
CONNECT_RETRIES = 3
BACKOFF_START = 0.5


def stream_with_retry(
    client: FishAudio,
    text_iter_factory: Callable[[], Generator[str, None, None]],
    **kwargs,
) -> Generator[bytes, None, None]:
    """对 client.tts.stream_websocket 做建连重试。

    text_iter_factory: 返回一个全新 text 迭代器的工厂。每次尝试都调一次；
    它应共享同一个底层队列，这样重连时之前没消费的句子还能接上。
    """
    delay = BACKOFF_START
    for attempt in range(CONNECT_RETRIES + 1):
        emitted = False
        try:
            for audio in client.tts.stream_websocket(text_iter_factory(), **kwargs):
                emitted = True
                yield audio
            return
        except Exception:
            # 已经出过音频 / 重试用尽 —— 交给调用方处理
            if emitted or attempt >= CONNECT_RETRIES:
                raise
            time.sleep(delay)
            delay *= 2
