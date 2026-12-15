"""Strict-idle Dreaming scheduler and background worker.

A Pending Dream request (from event accumulation or scheduled fallback) never
starts Dreaming directly: the scheduler only runs it after the foreground has
been strictly idle for a sustained window (no user message, model generation,
TTS playback, or active interaction task). Foreground activity always wins:
while waiting, any foreground signal resets the idle window and the persisted
request simply stays pending.

The scheduler runs on its own daemon thread. :meth:`DreamingScheduler.tick`
performs one deterministic scheduling step, so tests can drive time with an
injected clock without real sleeps.

All initial durations below are unvalidated starting values from the prototype
spec (§4.4), not measured optima.
"""

from __future__ import annotations

import logging
import threading
import time
from collections.abc import Callable
from datetime import datetime

from ollama import chat as ollama_chat

from brain.memory.dreaming.models import DreamingResult, DreamRequest
from brain.memory.dreaming.queue import (
    DEFAULT_EVENT_THRESHOLD_COUNT,
    DEFAULT_EVENT_THRESHOLD_VALUE,
    DEFAULT_HIGH_PRIORITY_IMPORTANCE,
    ExperienceQueue,
)
from brain.memory.dreaming.run import Dreaming
from brain.memory.dreaming.store import DreamingStore
from config.models import LLM

logger = logging.getLogger(__name__)

#: Unvalidated initial values (§4.4): 5 minutes idle, 1 hour fallback.
DEFAULT_IDLE_DURATION = 300.0
DEFAULT_SCHEDULED_FALLBACK_INTERVAL = 3600.0
DEFAULT_POLL_INTERVAL = 1.0

SCHEDULED_FALLBACK_REASON = "scheduled_fallback"


class ForegroundActivity:
    """Thread-safe foreground busy/idle signals with an injectable clock.

    Instantaneous signals (``user_message``) only touch ``last_activity``.
    Interval signals (generation, playback, interaction) are busy while active
    and also touch ``last_activity`` when they end, so the idle window starts
    after the foreground actually stops, not when it started.
    """

    def __init__(self, *, clock: Callable[[], float] = time.monotonic) -> None:
        self._clock = clock
        self._lock = threading.Lock()
        self._last_activity = clock()
        self._generating = 0
        self._interactions = 0
        self._playback_active = False

    @property
    def clock(self) -> Callable[[], float]:
        return self._clock

    @property
    def busy(self) -> bool:
        with self._lock:
            return self._busy_unlocked()

    def _busy_unlocked(self) -> bool:
        return self._generating > 0 or self._interactions > 0 or self._playback_active

    def _touch_unlocked(self) -> None:
        self._last_activity = self._clock()

    def touch(self) -> None:
        """Record an instantaneous foreground activity now."""
        with self._lock:
            self._touch_unlocked()

    def user_message(self) -> None:
        """A new user message arrived; restarts the idle window."""
        self.touch()

    def generation_started(self) -> None:
        with self._lock:
            self._generating += 1
            self._touch_unlocked()

    def generation_finished(self) -> None:
        with self._lock:
            self._generating = max(0, self._generating - 1)
            self._touch_unlocked()

    def playback_started(self) -> None:
        with self._lock:
            self._playback_active = True
            self._touch_unlocked()

    def playback_finished(self) -> None:
        with self._lock:
            self._playback_active = False
            self._touch_unlocked()

    def set_playback_busy(self, busy: bool) -> None:
        """Adapter for sources that report play/stop edges (PlaybackWorker)."""
        with self._lock:
            self._playback_active = bool(busy)
            self._touch_unlocked()

    def interaction_started(self) -> None:
        with self._lock:
            self._interactions += 1
            self._touch_unlocked()

    def interaction_finished(self) -> None:
        with self._lock:
            self._interactions = max(0, self._interactions - 1)
            self._touch_unlocked()

    def last_activity_at(self) -> float:
        with self._lock:
            return self._last_activity

    def idle_elapsed(self, now: float | None = None) -> float:
        """Seconds since the last foreground activity (0 while busy)."""
        with self._lock:
            if self._busy_unlocked():
                return 0.0
            current = self._clock() if now is None else now
            return max(0.0, current - self._last_activity)

    def is_strictly_idle(self, duration: float, *, now: float | None = None) -> bool:
        """True only when not busy and idle for at least ``duration`` seconds."""
        with self._lock:
            if self._busy_unlocked():
                return False
            current = self._clock() if now is None else now
            return current - self._last_activity >= duration


class DreamingScheduler:
    """Background scheduler gating persisted Dream requests on strict idle.

    Event-threshold triggers go through :meth:`ExperienceQueue.pending_dream`;
    scheduled fallback creates a persisted request directly in the dreaming
    store when the fallback interval elapses. Both paths only create a Pending
    Dream request and both share the same strict idle gate before a run starts.
    """

    def __init__(
        self,
        memory=None,
        *,
        queue: ExperienceQueue | None = None,
        store: DreamingStore | None = None,
        dreaming: Dreaming | None = None,
        foreground: ForegroundActivity | None = None,
        clock: Callable[[], float] = time.monotonic,
        idle_duration: float = DEFAULT_IDLE_DURATION,
        scheduled_interval: float | None = DEFAULT_SCHEDULED_FALLBACK_INTERVAL,
        poll_interval: float = DEFAULT_POLL_INTERVAL,
        threshold_count: int = DEFAULT_EVENT_THRESHOLD_COUNT,
        threshold_value: float = DEFAULT_EVENT_THRESHOLD_VALUE,
        high_priority: float = DEFAULT_HIGH_PRIORITY_IMPORTANCE,
        chat_fn: Callable[..., object] = ollama_chat,
        model: str = LLM,
        temperature: float = 0.1,
        max_tokens: int = 600,
        timestamp_clock=datetime.now,
        relationship_context_provider: Callable[[], list[dict]] | None = None,
    ) -> None:
        source = queue.path if queue is not None else None
        if source is None and memory is not None:
            source = getattr(memory, "path", memory)
        if source is None and store is not None:
            source = store.path
        if source is None:
            raise ValueError("DreamingScheduler needs memory, queue or store")

        self._owns_queue = queue is None
        self._owns_store = store is None
        self._owns_dreaming = dreaming is None
        self._queue = queue or ExperienceQueue(source, clock=timestamp_clock)
        self._store = store or DreamingStore(source, clock=timestamp_clock)
        self._dreaming = dreaming or Dreaming(
            memory if memory is not None else source,
            chat_fn=chat_fn,
            model=model,
            temperature=temperature,
            max_tokens=max_tokens,
            clock=timestamp_clock,
        )
        self._relationship_context_provider = relationship_context_provider
        self._foreground = foreground or ForegroundActivity(clock=clock)
        self._clock = clock
        self._idle_duration = float(idle_duration)
        interval = (
            float(scheduled_interval)
            if scheduled_interval is not None and scheduled_interval > 0
            else None
        )
        self._scheduled_interval = interval
        self._next_scheduled_at = (
            self._clock() + interval if interval is not None else None
        )
        self._poll_interval = max(0.001, float(poll_interval))
        self._threshold_count = int(threshold_count)
        self._threshold_value = float(threshold_value)
        self._high_priority = float(high_priority)
        self._tick_lock = threading.Lock()
        self._stop_event = threading.Event()
        self._thread: threading.Thread | None = None
        self._started = False
        self._closed = False
        self.last_result: DreamingResult | None = None
        self.last_error: BaseException | None = None

    @property
    def foreground(self) -> ForegroundActivity:
        return self._foreground

    @property
    def idle_duration(self) -> float:
        return self._idle_duration

    @property
    def scheduled_interval(self) -> float | None:
        return self._scheduled_interval

    @property
    def running(self) -> bool:
        thread = self._thread
        return bool(self._started and thread is not None and thread.is_alive())

    def pending_request(self) -> DreamRequest | None:
        """The persisted Pending Dream request for the current checkpoint."""
        return self._store.find_pending_dream_request(self._queue.checkpoint())

    def _advance_schedule(self, now: float) -> bool:
        interval = self._scheduled_interval
        if interval is None or self._next_scheduled_at is None:
            return False
        if now < self._next_scheduled_at:
            return False
        missed = int((now - self._next_scheduled_at) // interval) + 1
        self._next_scheduled_at += missed * interval
        return True

    def _request_for_tick(self, now: float) -> DreamRequest | None:
        checkpoint = self._queue.checkpoint()
        scheduled_fired = self._advance_schedule(now)

        existing = self._store.find_pending_dream_request(checkpoint)
        if existing is not None:
            return existing

        request = self._queue.pending_dream(
            threshold_count=self._threshold_count,
            threshold_value=self._threshold_value,
            high_priority=self._high_priority,
        )
        if request is not None:
            return request

        if scheduled_fired:
            events = self._store.pending_events(since_checkpoint=checkpoint)
            return self._store.create_dream_request(
                reason=SCHEDULED_FALLBACK_REASON,
                event_count=len(events),
                total_value=sum(event.importance for event in events),
                trigger_checkpoint=checkpoint,
            )
        return None

    def tick(self, *, now: float | None = None) -> DreamingResult | None:
        """One scheduling step: ensure a request, then run only if strict idle.

        Tests inject a fake clock and call this directly. Failures are kept on
        ``last_error`` so a background worker keeps running; the persisted
        request remains pending for a later retry.
        """
        with self._tick_lock:
            current = self._clock() if now is None else now
            try:
                request = self._request_for_tick(current)
                if request is None:
                    return None
                if not self._foreground.is_strictly_idle(
                    self._idle_duration, now=current
                ):
                    return None
                if self._relationship_context_provider is not None:
                    result = self._dreaming.run_once(
                        relationship_context=self._relationship_context_provider()
                    )
                else:
                    result = self._dreaming.run_once()
                self.last_result = result
                self.last_error = None
                return result
            except Exception as exc:
                self.last_error = exc
                logger.debug("dreaming tick failed", exc_info=True)
                return None

    def start(self) -> None:
        """Start the background daemon thread (idempotent)."""
        if self._closed:
            raise RuntimeError("DreamingScheduler is closed")
        if self._started:
            return
        self._started = True
        self._thread = threading.Thread(target=self._loop, name="dreaming", daemon=True)
        self._thread.start()

    def _loop(self) -> None:
        while not self._stop_event.is_set():
            try:
                self.tick()
            except Exception:  # tick normally catches; keep the thread alive
                logger.debug("dreaming worker tick failed", exc_info=True)
            self._stop_event.wait(self._poll_interval)

    def stop(self) -> None:
        """Signal the worker, join its thread, and close owned stores."""
        self._stop_event.set()
        thread = self._thread
        if thread is not None and thread.is_alive():
            try:
                thread.join()
            except KeyboardInterrupt:
                logger.debug("dreaming worker join interrupted")
        self._close_owned()

    def close(self) -> None:
        self.stop()

    def _close_owned(self) -> None:
        if self._closed:
            return
        self._closed = True
        if self._owns_dreaming:
            try:
                self._dreaming.close()
            except Exception:
                logger.debug("dreaming close failed", exc_info=True)
        if self._owns_store:
            try:
                self._store.close()
            except Exception:
                logger.debug("dreaming store close failed", exc_info=True)
        if self._owns_queue:
            try:
                self._queue.close()
            except Exception:
                logger.debug("dreaming queue close failed", exc_info=True)

    def __enter__(self) -> "DreamingScheduler":
        return self

    def __exit__(self, *exc) -> None:
        self.stop()


# "Dreaming Worker" is the same object: the scheduler owns the background thread.
DreamingWorker = DreamingScheduler
