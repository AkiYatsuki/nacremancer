"""Central configuration: model ids and env-driven switches.

Model ids are plain constants. Environment flags are functions so importing a
module has no side effects and tests can change the environment between calls.
"""

from __future__ import annotations

import os
from pathlib import Path

SYSTEM_ONE_MODEL = "kev:0.8b-mxfp8"
LLM = "my-rocinante"
DREAM_BACKEND = "siliconflow"
DREAM_LLM = "deepseek-ai/DeepSeek-V4.1-Flash"
SILICONFLOW_BASE_URL = "https://api.siliconflow.cn/v1"

PERSONA_ENV = "NACRE_PERSONA"

_TRUTHY = {"1", "true", "yes", "on"}
_FALSY = {"0", "false", "no", "off"}


def _flag(name: str, *, default: bool = False) -> bool:
    raw = os.environ.get(name)
    if raw is None or not raw.strip():
        return default
    value = raw.strip().lower()
    if value in _TRUTHY:
        return True
    if value in _FALSY:
        return False
    return default


def memory_write_enabled() -> bool:
    """Whether long-term memory / relationship writes are enabled.

    Unset, blank or truthy defaults to enabled. A false value
    (``0``/``false``/``no``/``off``) turns the session temporary: it still
    reads long-term context, but writes nothing.
    """
    return _flag("NACRE_MEMORY_WRITE", default=True)


def debug_enabled() -> bool:
    return _flag("NACRE_DEBUG")


def debug_stderr_enabled() -> bool:
    return _flag("NACRE_DEBUG_STDERR")


def debug_dir() -> Path:
    return Path(os.environ.get("NACRE_DEBUG_DIR", "logs"))


def debug_path() -> Path | None:
    raw = os.environ.get("NACRE_DEBUG_PATH")
    if raw is None or not raw.strip():
        return None
    return Path(raw)


def timing_enabled() -> bool:
    return _flag("NACRE_TIMING")


def relationship_log_enabled() -> bool:
    return _flag("NACRE_RELATIONSHIP_LOG")


def notice_max_workers() -> int:
    return int(os.environ.get("NACRE_NOTICE_MAX_WORKERS", "1"))


def audio_dump_path() -> str | None:
    raw = os.environ.get("NACRE_AUDIO_DUMP")
    return raw if raw else None


def persona_override_path() -> str:
    return os.environ.get(PERSONA_ENV, "").strip()


def siliconflow_base_url() -> str:
    return os.environ.get("SILICONFLOW_BASE_URL", SILICONFLOW_BASE_URL)
