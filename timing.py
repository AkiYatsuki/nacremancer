"""调试时间线：默认静默。

输出优先级：
1. 开了 ``NACRE_DEBUG``：写进 trace 文件（logger ``timing``），终端保持只有对白；
2. 只开了 ``NACRE_TIMING``：写 stderr（保留旧的单独计时用法）；
3. 都没开：什么都不做。

这样 ``NACRE_TIMING`` 不再需要和 ``NACRE_DEBUG`` 一起开，也不会再干扰对白。
"""

import logging
import os
import sys
import time

ENABLED = os.environ.get("NACRE_TIMING", "").strip().lower() in (
    "1",
    "true",
    "yes",
    "on",
)

# 进程启动时刻：不传 since 时，elapsed 相对它计算。
_T0 = time.perf_counter()

_logger = logging.getLogger("timing")


def stamp(label: str, since: float | None = None) -> None:
    """输出一行带耗时前缀的调试信息；未启用时什么也不做。

    since: 计时起点（perf_counter 值）。省略则以模块导入时刻为起点。
    """
    if not ENABLED and not _logger.isEnabledFor(logging.DEBUG):
        return
    elapsed = time.perf_counter() - (_T0 if since is None else since)
    message = f"[{elapsed:7.3f}s] {label}"
    # NACRE_DEBUG on: the trace file owns timing, so the terminal stays clean.
    if _logger.isEnabledFor(logging.DEBUG):
        _logger.debug(message)
        return
    print(message, file=sys.stderr, flush=True)
