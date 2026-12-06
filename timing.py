"""调试时间线：默认静默，`ANI_TIMING=1` 时输出统一的 `[  0.123s] label`。

chat.py 与 feel.py 共用这里的格式，避免两边时间戳样式漂移。
"""

import os
import time

ENABLED = os.environ.get("ANI_TIMING", "").strip().lower() in (
    "1",
    "true",
    "yes",
    "on",
)

# 进程启动时刻：不传 since 时，elapsed 相对它计算。
_T0 = time.perf_counter()


def stamp(label: str, since: float | None = None) -> None:
    """打印一行带耗时前缀的调试信息；未启用时什么也不做。

    since: 计时起点（perf_counter 值）。省略则以模块导入时刻为起点。
    """
    if not ENABLED:
        return
    elapsed = time.perf_counter() - (_T0 if since is None else since)
    print(f"[{elapsed:7.3f}s] {label}", flush=True)
