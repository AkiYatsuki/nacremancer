"""调试时间线：默认静默，`ANI_TIMING=1` 时输出统一的 `[  0.123s] label`。

输出走 **stderr**，把 stdout 留给 Ani 的对白：否则时间戳会插进正在流式打印
的句子里。想只看对白：`python chat.py 2>/dev/null`；想只看时间线：
`python chat.py 2>&1 >/dev/null`。

chat.py 与 feel.py 共用这里的格式，避免两边时间戳样式漂移。
"""

import os
import sys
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
    print(f"[{elapsed:7.3f}s] {label}", file=sys.stderr, flush=True)
