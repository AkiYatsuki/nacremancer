"""Background notice worker: serialize state updates off the chat thread.

Notice calls the same local model as the reply. Run one state's model call at
a time by default and yield while the reply is generating, so notice never
starves the next reply (measured: concurrent notice requests push reply
first-token latency from ~0.15s to ~2.4s for one extra request in flight and
~6.9s for three). Raise NACRE_NOTICE_MAX_WORKERS only together with
OLLAMA_NUM_PARALLEL so a slot always stays free for the reply.
"""

from __future__ import annotations

import logging
import queue
import threading
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass
from typing import Any

from nacremancer import config

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class NoticeJob:
    """One turn's frozen input, handed to the background notice worker.

    ``new_turn`` is this turn's user message and reply (the extraction target);
    ``history`` is the prior conversation for context only. Both are snapshotted
    on the main thread (so a later turn cannot leak in). Scene and relationship
    are read when the worker actually runs, so each notice sees the result of
    the notice before it.
    """

    new_turn: tuple[dict, ...] = ()
    history: tuple[dict, ...] = ()
    session_id: str | None = None
    turn_id: int | None = None
    with_whom: str | None = None


class NoticeWorker:
    """Single worker thread that runs notice jobs FIFO.

    ``run(job, before_lane)`` is injected: the worker owns the queue, thread,
    drain and the chat-idle gate; the caller owns what a notice job does.
    ``before_lane`` blocks between lanes while a reply is generating, but is a
    no-op while draining at shutdown so the last turns still persist.
    """

    def __init__(
        self,
        run: Callable[[NoticeJob, Callable[[], None]], None],
        *,
        max_workers: int | None = None,
        foreground=None,
    ) -> None:
        self._run = run
        self.max_workers = (
            config.notice_max_workers() if max_workers is None else max_workers
        )
        self._foreground = foreground
        self._queue: "queue.Queue[NoticeJob | None]" = queue.Queue()
        self._chat_idle = threading.Event()
        self._chat_idle.set()
        self._draining = threading.Event()
        self._started = False
        self._thread = threading.Thread(target=self._loop, name="notice", daemon=True)

    @property
    def chat_idle(self) -> threading.Event:
        """Set while no reply is generating; notice waits on it between lanes."""
        return self._chat_idle

    def generation_started(self) -> None:
        """Main thread: the chat model is busy generating a reply."""
        self._chat_idle.clear()
        if self._foreground is not None:
            self._foreground.generation_started()

    def generation_finished(self) -> None:
        """Main thread: the LLM stream ended; notice may start its next lane."""
        self._chat_idle.set()
        if self._foreground is not None:
            self._foreground.generation_finished()

    def start(self) -> None:
        if self._started:
            return
        self._started = True
        self._thread.start()

    def submit(
        self,
        new_turn: Iterable[Mapping[str, Any]],
        *,
        history: Iterable[Mapping[str, Any]] = (),
        session_id: str | None = None,
        turn_id: int | None = None,
        with_whom: str | None = None,
    ) -> None:
        """Freeze this turn's input and queue it (non-blocking, main thread)."""
        self._queue.put(
            NoticeJob(
                new_turn=tuple(dict(turn) for turn in new_turn),
                history=tuple(dict(turn) for turn in history),
                session_id=session_id,
                turn_id=turn_id,
                with_whom=with_whom,
            )
        )

    def stop(self) -> None:
        """Drain pending notice jobs so the last turn is persisted, then stop."""
        if not self._started:
            return
        self._draining.set()  # stop yielding: drain at full speed on exit
        self._queue.put(None)
        try:
            self._thread.join()
        except KeyboardInterrupt:  # let a second Ctrl-C leave immediately
            logger.debug("notice worker join interrupted")

    def _before_lane(self) -> None:
        if self._draining.is_set():
            return
        self._chat_idle.wait()

    def _loop(self) -> None:
        while True:
            job = self._queue.get()
            if job is None:
                return
            logger.debug("notice | start")
            try:
                self._run(job, self._before_lane)
            except Exception:  # notice is best-effort; never break the loop
                logger.debug("notice stage failed", exc_info=True)
