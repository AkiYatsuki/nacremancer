"""Single-owner audio playback: replies play one at a time, in submit order.

The companion cycle decoupled generation from playback (see ``nacremancer/voice/reply.py``): a
reply's text is ready to persist the moment the LLM stream ends, while its audio
may still be synthesizing and playing. That means several replies can overlap in
generation, but audio must stay strictly serial — one ``ffplay`` process, one
reply audible at a time.

:class:`PlaybackWorker` owns that single ``ffplay``. Each reply calls
:meth:`PlaybackWorker.open_turn` to get a queue its synthesizer feeds and
terminates with ``None``; a background thread drains the turns FIFO. A reply's
audio is therefore queued behind the one currently playing instead of opening a
second player.

Kept free of model/TTS imports so the ordering rules can be unit-tested without
touching the network or the companion's stores.
"""

from __future__ import annotations

import logging
import queue
import subprocess
import threading
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Protocol

from nacremancer import config

logger = logging.getLogger(__name__)


class Player(Protocol):
    """The slice of the ffplay wrapper playback depends on."""

    def write(self, chunk: bytes) -> None: ...

    def close(self) -> None: ...


class FFplayPlayer:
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


@dataclass
class _Turn:
    audio: "queue.Queue[bytes | None]" = field(default_factory=queue.Queue)
    on_first: Callable[[], None] | None = None
    on_done: Callable[[], None] | None = None


class PlaybackWorker:
    """Serializes one player across replies; a single background thread plays.

    ``player_factory`` is injected so tests can drive a fake player. A player is
    opened lazily on a turn's first chunk and closed at the turn's ``None``
    sentinel, so an abstained (silent) reply never opens ``ffplay``.
    """

    def __init__(
        self,
        player_factory: Callable[[], Player],
        *,
        on_busy_change: Callable[[bool], None] | None = None,
    ) -> None:
        self._factory = player_factory
        self._jobs: "queue.Queue[_Turn | None]" = queue.Queue()
        self._dump_path = config.audio_dump_path()
        self._on_busy_change = on_busy_change
        self._pending_turns = 0
        self._busy = False
        self._state_lock = threading.Lock()
        self._thread = threading.Thread(target=self._run, name="playback", daemon=True)
        self._thread.start()

    @property
    def busy(self) -> bool:
        with self._state_lock:
            return self._busy

    def _set_turn_active(self, active: bool) -> None:
        notify: bool | None = None
        with self._state_lock:
            if active:
                self._pending_turns += 1
                if not self._busy:
                    self._busy = True
                    notify = True
            else:
                self._pending_turns = max(0, self._pending_turns - 1)
                if self._pending_turns == 0 and self._busy:
                    self._busy = False
                    notify = False
        if notify is not None and self._on_busy_change is not None:
            try:
                self._on_busy_change(notify)
            except Exception:  # foreground signal must not break playback
                logger.debug("playback busy callback failed", exc_info=True)

    def open_turn(
        self,
        *,
        on_first: Callable[[], None] | None = None,
        on_done: Callable[[], None] | None = None,
    ) -> "queue.Queue[bytes | None]":
        """Register a reply and return the queue to feed with its audio.

        The queue must end with ``None`` once the synthesizer is done (it always
        emits it in ``finally``), which closes that turn's player.
        """
        turn = _Turn(on_first=on_first, on_done=on_done)
        self._set_turn_active(True)
        self._jobs.put(turn)
        return turn.audio

    def close(self) -> None:
        """Stop after the turns already queued have played (best-effort)."""
        self._jobs.put(None)

    def _run(self) -> None:
        dump_file = open(self._dump_path, "wb") if self._dump_path else None
        try:
            while True:
                turn = self._jobs.get()
                if turn is None:
                    return
                self._play(turn, dump_file)
        finally:
            if dump_file is not None:
                dump_file.close()

    def _play(self, turn: _Turn, dump_file) -> None:
        player: Player | None = None
        try:
            while (chunk := turn.audio.get()) is not None:
                if player is None:
                    # Deferred: a silent reply should not open ffplay at all.
                    player = self._factory()
                    if turn.on_first is not None:
                        turn.on_first()
                if dump_file is not None:
                    dump_file.write(chunk)
                player.write(chunk)
        except Exception:  # playback is best-effort; never break the loop
            logger.debug("playback failed", exc_info=True)
        finally:
            if player is not None:
                try:
                    player.close()
                except Exception:  # a dead ffplay must not kill the worker
                    logger.debug("player close failed", exc_info=True)
            if turn.on_done is not None:
                turn.on_done()
            self._set_turn_active(False)
