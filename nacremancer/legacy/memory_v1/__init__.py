"""Public entry point for the lightweight memory module.

The surface is intentionally two operations:

- :meth:`Memory.remember` — write one session-level entry.
- :meth:`Memory.recall` — search entries by keyword, optionally scoped to one
  person (``with_whom``) and/or one topic (``topic``).

Writes are driven by the companion cycle: when Ani notices something worth
keeping, that stage calls ``remember``. This module does not decide salience,
summarize conversations, or run an extraction pipeline.
"""

import uuid
from collections.abc import Iterable
from datetime import datetime, timezone
from pathlib import Path

from brain. import retrieval
from brain..attribution import normalize_attribution
from brain..models import MemoryEntry
from brain..store import Store

__all__ = ["Memory", "MemoryEntry"]

DEFAULT_DB_PATH = Path("data") / "memory" / "ani_memory.sqlite3"


def _clean_keywords(keywords: Iterable[str] | str | None) -> tuple[str, ...]:
    if not keywords:
        return ()
    if isinstance(keywords, str):
        keywords = keywords.split()
    cleaned: list[str] = []
    for keyword in keywords:
        text = str(keyword).strip()
        if text and text not in cleaned:
            cleaned.append(text)
    return tuple(cleaned)


class Memory:
    """Session-level memories backed by a local SQLite file."""

    def __init__(
        self, path=DEFAULT_DB_PATH, *, clock=datetime.now, read_only: bool = False
    ) -> None:
        self._store = Store(path, read_only=read_only)
        self._clock = clock

    @property
    def path(self) -> Path:
        """Database file this memory instance is backed by."""
        return self._store.path

    def _now(self) -> str:
        return self._clock().astimezone(timezone.utc).isoformat()

    def remember(
        self,
        content: str,
        *,
        topic: str | None = None,
        keywords: Iterable[str] | str | None = (),
        with_whom: str | None = None,
        happened_at: str | None = None,
        experience: dict | None = None,
        speaker: str | None = None,
        experiencer: str | None = None,
        actor: str | None = None,
        subject: str | None = None,
    ) -> str:
        """Append one memory entry and return its id.

        ``happened_at`` is when the remembered thing happened; it defaults to
        now. ``with_whom`` is the relationship subject id (or another stable
        person key) and is the handle for person-scoped recall. ``experience``
        optionally carries an importance signal; when given, the matching
        Experience Event is inserted in the same transaction.
        """
        if not isinstance(content, str) or not content.strip():
            raise ValueError("memory content must be non-empty text")
        now = self._now()
        exp = experience or {}
        speaker = normalize_attribution(
            speaker if speaker is not None else exp.get("speaker")
        )
        experiencer = normalize_attribution(
            experiencer if experiencer is not None else exp.get("experiencer")
        )
        actor = normalize_attribution(actor if actor is not None else exp.get("actor"))
        subject = normalize_attribution(
            subject if subject is not None else exp.get("subject")
        )
        entry = MemoryEntry(
            id=uuid.uuid4().hex,
            content=content.strip(),
            topic=topic.strip() if topic else None,
            keywords=_clean_keywords(keywords),
            with_whom=with_whom.strip() if with_whom else None,
            subject=subject,
            happened_at=happened_at or now,
            recorded_at=now,
        )
        event = None
        if experience is not None:
            importance = float(experience["importance"])
            if importance < 0:
                raise ValueError("experience importance must be non-negative")
            event = {
                "id": uuid.uuid4().hex,
                "timestamp": experience.get("timestamp") or now,
                "content": entry.content,
                "importance": importance,
                "source_id": entry.id,
                "topic": entry.topic,
                "keywords": " ".join(entry.keywords),
                "with_whom": entry.with_whom,
                "speaker": speaker,
                "experiencer": experiencer,
                "actor": actor,
                "subject": subject,
            }
        if event is None:
            self._store.insert_entry(entry)
        else:
            self._store.insert_entry_with_event(entry, event)
        return entry.id

    def recall(
        self,
        query: str = "",
        *,
        limit: int = 5,
        with_whom: str | None = None,
        topic: str | None = None,
    ) -> list[MemoryEntry]:
        """Search memories; an empty query with ``with_whom`` or ``topic``
        returns the most recent matching entries (e.g. the latest session
        summary)."""
        return retrieval.recall(
            self._store, query, limit, with_whom=with_whom, topic=topic
        )

    def close(self) -> None:
        self._store.close()

    def __enter__(self) -> "Memory":
        return self

    def __exit__(self, *exc) -> None:
        self.close()
