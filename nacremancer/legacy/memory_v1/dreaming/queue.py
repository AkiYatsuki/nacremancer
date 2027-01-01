"""Wake-time Experience Queue and event-accumulation Dream request logic."""

from __future__ import annotations

import sqlite3
from datetime import datetime
from pathlib import Path

from brain..dreaming.models import DreamRequest, ExperienceEvent
from brain..dreaming.store import DreamingStore

DEFAULT_EVENT_THRESHOLD_COUNT = 10
DEFAULT_EVENT_THRESHOLD_VALUE = 10.0
DEFAULT_HIGH_PRIORITY_IMPORTANCE = 3.0


def _resolve_path(source) -> str | Path:
    path = getattr(source, "path", source)
    return path


class ExperienceQueue:
    """Durable append-only queue of wake-time experience events.

    Events are read incrementally by checkpoint (the last completed Dreaming
    run's output checkpoint) and keep a persistent ``processing_status``. The
    queue can raise a persisted Pending Dream request; it never starts a run.
    """

    def __init__(self, source, *, clock=datetime.now) -> None:
        self._store = DreamingStore(_resolve_path(source), clock=clock)
        self._clock = clock

    @property
    def path(self) -> Path:
        """Database file this queue is backed by."""
        return self._store.path

    def enqueue(
        self,
        content: str,
        *,
        importance: float,
        source_id: str,
        timestamp: str | None = None,
        topic: str | None = None,
        keywords=(),
        with_whom: str | None = None,
        speaker: str | None = None,
        experiencer: str | None = None,
        actor: str | None = None,
        subject: str | None = None,
    ) -> ExperienceEvent:
        return self._store.enqueue_event(
            content,
            importance=importance,
            source_id=source_id,
            timestamp=timestamp,
            topic=topic,
            keywords=keywords,
            with_whom=with_whom,
            speaker=speaker,
            experiencer=experiencer,
            actor=actor,
            subject=subject,
        )

    def checkpoint(self) -> int:
        """Last checkpoint advanced by a completed run (0 when none)."""
        return self._store.latest_checkpoint()

    def pending(self, *, since_checkpoint: int | None = None) -> list[ExperienceEvent]:
        """Pending events after ``since_checkpoint`` (default: latest checkpoint)."""
        if since_checkpoint is None:
            since_checkpoint = self.checkpoint()
        return self._store.pending_events(since_checkpoint=since_checkpoint)

    def mark_processed(self, event_ids) -> int:
        """Persist processing status for events handled outside a run commit."""
        return self._store.mark_processed(list(event_ids))

    def pending_dream(
        self,
        *,
        threshold_count: int = DEFAULT_EVENT_THRESHOLD_COUNT,
        threshold_value: float = DEFAULT_EVENT_THRESHOLD_VALUE,
        high_priority: float = DEFAULT_HIGH_PRIORITY_IMPORTANCE,
    ) -> DreamRequest | None:
        """Return a persisted Pending Dream request when events meet a trigger.

        Ordinary events accumulate by count or equivalent value score; a single
        high-priority event also qualifies. This method only creates/returns the
        request row; it never runs Dreaming.
        """
        checkpoint = self.checkpoint()
        events = self._store.pending_events(since_checkpoint=checkpoint)
        if not events:
            return None
        count = len(events)
        total_value = sum(event.importance for event in events)
        has_high_priority = any(event.importance >= high_priority for event in events)
        if has_high_priority:
            reason = "high_priority"
        elif count >= threshold_count:
            reason = "threshold_count"
        elif total_value >= threshold_value:
            reason = "threshold_value"
        else:
            return None
        existing = self._store.find_pending_dream_request(checkpoint)
        if existing is not None:
            return existing
        try:
            return self._store.create_dream_request(
                reason=reason,
                event_count=count,
                total_value=total_value,
                trigger_checkpoint=checkpoint,
            )
        except sqlite3.IntegrityError:
            existing = self._store.find_pending_dream_request(checkpoint)
            if existing is not None:
                return existing
            raise

    def close(self) -> None:
        self._store.close()

    def __enter__(self) -> "ExperienceQueue":
        return self

    def __exit__(self, *exc) -> None:
        self.close()
