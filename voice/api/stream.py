"""LLM -> Fish Audio TTS -> 扬声器 的低延迟流式管线。

延迟关键点（实测）：
- ollama 冷启动加载模型约 19s，必须在程序启动时预热，不能等用户开口
- 每 chunk 新起一个 ffplay 约 458ms 静音，必须常驻单进程
- ffplay 从管道读 mp3 默认要 49ms 才开始解码，加 -f mp3 -probesize 32 降到 28ms
"""

import os
import subprocess
import sys
import time

import ollama
from fishaudio import FishAudio

MODEL = "ani"
PROMPT = "你好，请介绍一下你自己。"
REFERENCE_ID = "98655a12fa944e26b274c535e5e03842"
TTS_MODEL = "s3-pro-free"

# 中文句末标点，用于把 token 流切成句子
SENTENCE_END = "。！？!?.;；\n"

# 每凑够几句话才发给 TTS。1 = 最低延迟，2~3 = 韵律更稳但平均多等一句。
SENTENCE_BATCH = int(os.environ.get("NACRE_SENTENCE_BATCH", "1"))

# 一批至少要有这么多字才发。防止 "..." 这类碎片各占一次 TTS 调用。
MIN_TEXT = int(os.environ.get("NACRE_MIN_TEXT", "8"))

TRACE = os.environ.get("NACRE_TRACE", "1") == "1"

T0 = time.perf_counter()


def stamp(label: str) -> None:
    if TRACE:
        # stderr: stdout is reserved for the persona's spoken text.
        print(
            f"[{time.perf_counter() - T0:7.3f}s] {label}", file=sys.stderr, flush=True
        )


def warmup_llm() -> None:
    """把模型提前加载进显存，避免第一次对话等 19s 冷启动。"""
    stamp("warmup: 开始加载模型")
    ollama.chat(
        model=MODEL,
        messages=[{"role": "user", "content": "hi"}],
        options={"num_predict": 1},
        keep_alive="30m",
    )
    stamp("warmup: 模型就绪")


def llm_tokens(prompt: str):
    """LLM 流式输出 -> 每累积 SENTENCE_BATCH 句切一块交给 TTS。"""
    stream = ollama.chat(
        model=MODEL,
        messages=[{"role": "user", "content": prompt}],
        stream=True,
        keep_alive="30m",
    )
    buf = ""
    sentences = []
    first = True
    for part in stream:
        text = part["message"]["content"]
        if not text:
            continue
        if first:
            stamp("LLM 首 token")
            first = False
        buf += text
        while True:
            ends = [buf.index(ch) for ch in SENTENCE_END if ch in buf]
            if not ends:
                break
            idx = min(ends)
            # 把连续的句末标点一起吃掉："..." / "！！" 不应拆成多个批次
            end = idx + 1
            while end < len(buf) and buf[end] in SENTENCE_END:
                end += 1
            sentences.append(buf[:end])
            buf = buf[end:]
            batch = "".join(sentences)
            if len(sentences) >= SENTENCE_BATCH and len(batch.strip()) >= MIN_TEXT:
                stamp(f"-> TTS  {len(batch)} 字: {batch[:16].strip()}...")
                yield batch
                sentences.clear()
    # 收尾：不足一批的句子 + 没有句末标点的残句
    if buf.strip():
        sentences.append(buf)
    if sentences:
        batch = "".join(sentences)
        stamp(f"-> TTS  {len(batch)} 字(收尾)")
        yield batch


class Player:
    """常驻一个 ffplay 进程持续吃 chunk，避免每块重启进程（每块约 458ms）。"""

    def __init__(self) -> None:
        self._proc = subprocess.Popen(
            [
                "ffplay",
                "-nodisp",
                "-autoexit",
                "-loglevel",
                "quiet",
                "-f",
                "mp3",  # 明说格式，跳过 demuxer 探测
                "-probesize",
                "32",
                "-analyzeduration",
                "0",
                "-",
            ],
            stdin=subprocess.PIPE,
        )

    def write(self, chunk: bytes) -> None:
        assert self._proc.stdin is not None
        self._proc.stdin.write(chunk)
        self._proc.stdin.flush()

    def close(self) -> None:
        if self._proc.stdin:
            try:
                self._proc.stdin.close()
            except BrokenPipeError, ValueError:  # ffplay already exited
                pass
        # Always reap the process even if the pipe was already broken.
        self._proc.wait()


def main() -> None:
    warmup_llm()

    client = FishAudio()
    stamp("开始合成")

    player = Player()
    first_audio = True
    try:
        for chunk in client.tts.stream_websocket(
            llm_tokens(PROMPT),
            reference_id=REFERENCE_ID,
            model=TTS_MODEL,
            latency="balanced",
        ):
            if first_audio:
                stamp(f"首块音频到达 ({len(chunk)} bytes)")
                first_audio = False
            player.write(chunk)
    finally:
        player.close()
        stamp("播放结束")


if __name__ == "__main__":
    main()
