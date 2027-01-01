"""Runtime debug trace that never contaminates the conversation output.

The persona's spoken lines are printed to **stdout** (``tag_formatting`` and
the ``print("<persona>:", ...)`` in ``chat.py`` / ``runtime/companion.py``). Debug records are
written to a **file** so a timestamp can never splice into a half-printed
sentence. Enable it with::

    NACRE_DEBUG=1 python chat.py
    NACRE_DEBUG=1 NACRE_DEBUG_STDERR=1 python chat.py   # mirror to stderr too
    NACRE_DEBUG=1 NACRE_DEBUG_PATH=/tmp/nacre.log python chat.py

The default log is ``logs/nacre-<pid>-<timestamp>.log`` (gitignored). Read it
live with ``tail -f logs/nacre-*.log`` while the companion runs.

Only records from this project's loggers are kept, so ``ollama`` / ``httpx``
debug noise never floods the trace.
"""

from __future__ import annotations

import logging
import os
import sys
from datetime import datetime
from pathlib import Path

_TRUE = {"1", "true", "yes", "on"}

ENABLED = os.environ.get("NACRE_DEBUG", "").strip().lower() in _TRUE
MIRROR_STDERR = os.environ.get("NACRE_DEBUG_STDERR", "").strip().lower() in _TRUE

_LOG_DIR = Path(os.environ.get("NACRE_DEBUG_DIR", "logs"))
_FORMAT = "%(asctime)s.%(msecs)03d %(levelname)-5s %(name)s | %(message)s"
_DATEFMT = "%H:%M:%S"

# Project loggers only: modules use ``logging.getLogger(__name__)``.
_ALLOWED_EXACT = {"runtime", "chat", "timing", "__main__"}
_ALLOWED_PREFIXES = ("brain.", "session.", "relationship.", "voice.", "runtime.")


class _ProjectOnly(logging.Filter):
    def filter(self, record: logging.LogRecord) -> bool:
        name = record.name
        return name in _ALLOWED_EXACT or name.startswith(_ALLOWED_PREFIXES)


_configured = False
_log_path: Path | None = None


def _default_path() -> Path:
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    return _LOG_DIR / f"nacre-{os.getpid()}-{stamp}.log"


def configure() -> Path | None:
    """Attach the trace handlers once. Returns the log path, or ``None``.

    Safe to call when ``NACRE_DEBUG`` is off: it does nothing and returns ``None``.
    """
    global _configured, _log_path
    if not ENABLED:
        return None
    if _configured:
        return _log_path

    _log_path = Path(os.environ.get("NACRE_DEBUG_PATH") or _default_path())
    formatter = logging.Formatter(_FORMAT, datefmt=_DATEFMT)

    try:
        if _log_path.parent:
            _log_path.parent.mkdir(parents=True, exist_ok=True)
        file_handler = logging.FileHandler(_log_path, encoding="utf-8")
    except OSError as exc:  # logging must never stop the companion from running
        print(f"[debug] could not open {_log_path}: {exc}", file=sys.stderr, flush=True)
        _log_path = None
        return None

    root = logging.getLogger()
    root.setLevel(logging.DEBUG)

    file_handler.setLevel(logging.DEBUG)
    file_handler.setFormatter(formatter)
    file_handler.addFilter(_ProjectOnly())
    root.addHandler(file_handler)

    if MIRROR_STDERR:
        stream_handler = logging.StreamHandler(sys.stderr)
        stream_handler.setLevel(logging.DEBUG)
        stream_handler.setFormatter(formatter)
        stream_handler.addFilter(_ProjectOnly())
        root.addHandler(stream_handler)

    _configured = True
    return _log_path
