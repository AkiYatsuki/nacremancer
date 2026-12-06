"""Public entry point for the memory system.

MEMORY.md §9 keeps the surface small. This phase adds ``remember`` (validated
episode provenance); ``recall`` / working state / ``supersede`` land in later
phases. ``Memory`` consumes the ``session`` package's data but never imports it
back, so the dependency direction stays ``session -> memory``.
"""

import uuid
from datetime import datetime, timezone
from pathlib import Path

from brain.memory import retrieval, writer
from brain.memory.models import (
    ROLES,
    MemoryCandidate,
    MemoryRecord,
    MemoryResult,
    MemorySource,
    MessageRecord,
    SessionRecord,
)
from brain.memory.store import Store

__all__ = [
    "Memory",
    "MemoryCandidate",
    "MemoryRecord",
    "MemoryResult",
    "MemorySource",
    "MessageRecord",
    "SessionRecord",
    "ROLES",
]

DEFAULT_DB_PATH = Path("data") / "memory" / "ani_memory.sqlite3"


class Memory:
    """Message archive backed by a local SQLite file."""

    def __init__(self, path=DEFAULT_DB_PATH, *, clock=datetime.now) -> None:
        self._store = Store(path)
        self._clock = clock

    def _now(self) -> str:
        return self._clock().astimezone(timezone.utc).isoformat()

    def record_message(self, session_id: str, role: str, content: str) -> str:
        """Persist exact conversation content and return ``message_id``."""
        if role not in ROLES:
            raise ValueError(f"invalid role {role!r}; expected one of {ROLES}")
        now = self._now()
        self._store.ensure_session(session_id, now)
        record = MessageRecord(
            id=uuid.uuid4().hex,
            session_id=session_id,
            role=role,
            content=content,
            created_at=now,
            sequence=self._store.next_sequence(session_id),
        )
        self._store.append_message(record)
        return record.id

    def get_messages(self, session_id: str) -> list[MessageRecord]:
        """Exact archived messages for a session, in order."""
        return self._store.get_messages(session_id)

    # -- derived memories --------------------------------------------------

    def remember(self, candidate: MemoryCandidate) -> str:
        """Validate provenance and append a derived memory; return its id."""
        return writer.append_memory(self._store, candidate, self._now())

    def get_memory(self, memory_id: str) -> MemoryRecord | None:
        return self._store.get_memory(memory_id)

    def get_memory_sources(self, memory_id: str) -> list[MemorySource]:
        return self._store.get_memory_sources(memory_id)

    def recall(self, query: str, limit: int = 5) -> list[MemoryResult]:
        """Return relevant memories with source metadata (§9)."""
        return retrieval.recall(self._store, query, limit, now=self._now())

    def rebuild_index(self) -> None:
        """Rebuild the keyword index from stored memories (§6.1)."""
        retrieval.rebuild_index(self._store)

    def supersede(self, old_id: str, new_id: str) -> None:
        """Mark an old fact superseded without deleting or rewriting it (§4.5)."""
        writer.supersede(self._store, old_id, new_id)

    def get_session(self, session_id: str) -> SessionRecord | None:
        return self._store.get_session(session_id)

    def backup(self, dest) -> None:
        self._store.backup(dest)

    def export(self) -> dict:
        return self._store.export_dict()

    def close(self) -> None:
        self._store.close()

    def __enter__(self) -> "Memory":
        return self

    def __exit__(self, *exc) -> None:
        self.close()
