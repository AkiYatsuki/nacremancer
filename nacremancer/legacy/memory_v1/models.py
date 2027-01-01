"""Records for the lightweight memory store.

A memory entry is one session-level note: what happened, when, about what,
with whom, and a short piece of content Ani chose to keep. Keep this module
free of I/O so entries can be constructed and compared in tests.
"""

from dataclasses import dataclass


@dataclass(frozen=True)
class MemoryEntry:
    """One stored memory. ``keywords`` are plain search terms, not tags."""

    id: str
    content: str
    happened_at: str
    recorded_at: str
    topic: str | None = None
    keywords: tuple[str, ...] = ()
    with_whom: str | None = None
    subject: str | None = None

    def as_dict(self) -> dict:
        return {
            "id": self.id,
            "content": self.content,
            "topic": self.topic,
            "keywords": list(self.keywords),
            "with_whom": self.with_whom,
            "subject": self.subject,
            "happened_at": self.happened_at,
            "recorded_at": self.recorded_at,
        }
