"""Thread-safe foreground busy/idle signals for the runtime.

NoticeWorker consults these signals to yield while a reply is generating, and
Companion drives them from the turn loop. Nothing here schedules background
work or persists state.
"""

from __future__ import annotations

import threading
import time
from collections.abc import Callable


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
