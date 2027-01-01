from time import perf_counter

import ollama

from nacremancer.config import LLM
from nacremancer.timing import stamp


def stream_tokens(messages):
    """Yield raw text chunks from the model as they arrive."""
    final = None
    t0 = perf_counter()
    for part in ollama.chat(
        model=LLM,
        messages=messages,
        stream=True,
        options={
            "num_predict": 300,
            # 反重复：不要把 repeat 窗口开成整个上下文（repeat_last_n=-1 会被
            # clamp 到 num_ctx，对 4096 token 全量施加 1.2 惩罚，导致模型崩成
            # Unicode/符号垃圾和同义词跑飞）。用有界窗口 + 温和惩罚。
            # DRY 参数在 Ollama 0.40.21 会被判为 invalid option 而静默忽略，故不再下发。
            "repeat_penalty": 1.1,
            "repeat_last_n": 256,
            "presence_penalty": 0.2,
            "frequency_penalty": 0.1,
            # 16GB 内存：8192 会让模型重载多花 ~9.5s，先维持 4096（历史由 chat.py 截断）。
            "num_ctx": 4096,
        },
    ):
        final = part  # every chunk carries the message; only the last carries usage
        text = part.message.content
        if text:
            yield text

    # Usage/timing live only on the final streaming chunk; log that one.
    # 受 NACRE_TIMING 开关控制，格式与 chat.py / feel.py 一致。
    # 字段多，续行缩进对齐，避免单行过长。
    if final is not None:
        stamp(
            "rocinante_usage\n"
            f"    prompt_eval_count={final.prompt_eval_count} "
            f"eval_count={final.eval_count} "
            f"done={final.done} "
            f"done_reason={final.done_reason}\n"
            f"    total_duration={final.total_duration} "
            f"load_duration={final.load_duration}\n"
            f"    prompt_eval_duration={final.prompt_eval_duration} "
            f"eval_duration={final.eval_duration}",
            since=t0,
        )
