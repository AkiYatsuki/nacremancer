"""Public entry point for the memory system.

``Memory`` is the shipped surface described in MEMORY.md §9, grouped by role:
archive (``record_message`` / ``get_messages`` / ``get_session``), write
(``remember`` / ``get_memory*`` / ``find_memory_for_source``), read/recall
(``recall`` / ``facts``), temporal updates (``supersede``), session working
state and extraction (``get_session_state`` / ``update_session_state`` /
``extract_session``), and maintenance (``rebuild_index`` /
``rebuild_semantic_index`` / ``backup`` / ``export`` / ``close``).

``Memory`` consumes the ``session`` package's data but never imports it back,
so the dependency direction stays ``session -> memory``.
"""

import uuid
from datetime import datetime, timezone
from pathlib import Path

from brain.memory import extract, retrieval, writer
from brain.memory.models import (
    ROLES,
    MemoryCandidate,
    MemoryRecord,
    MemoryResult,
    MemorySource,
    MessageRecord,
    SessionRecord,
)
from brain.memory.session import WorkingState
from brain.memory.store import Store

__all__ = [
    "Memory",
    "MemoryCandidate",
    "MemoryRecord",
    "MemoryResult",
    "MemorySource",
    "MessageRecord",
    "SessionRecord",
    "WorkingState",
    "ROLES",
]

DEFAULT_DB_PATH = Path("data") / "memory" / "ani_memory.sqlite3"


class Memory:
    """Message archive backed by a local SQLite file."""

    def __init__(
        self, path=DEFAULT_DB_PATH, *, clock=datetime.now, embedder=None
    ) -> None:
        self._store = Store(path)
        self._clock = clock
        self._embedder = embedder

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
        memory_id = writer.append_memory(self._store, candidate, self._now())
        if self._embedder is not None:
            # Embeddings are optional: a failure here must not lose the memory.
            try:
                retrieval.index_memory_embedding(
                    self._store, memory_id, self._embedder, self._now()
                )
            except Exception:
                pass
        return memory_id

    def get_memory(self, memory_id: str) -> MemoryRecord | None:
        return self._store.get_memory(memory_id)

    def get_memory_sources(self, memory_id: str) -> list[MemorySource]:
        return self._store.get_memory_sources(memory_id)

    def get_memory_links(self, memory_id: str) -> list[MemoryRecord]:
        """Source episodes a reflection links to (its supporting evidence)."""
        linked = self._store.get_linked_memory_ids(memory_id)
        return [record for record in map(self._store.get_memory, linked) if record]

    def find_memory_for_source(self, message_id: str, kind: str) -> MemoryRecord | None:
        """A memory of ``kind`` already citing ``message_id`` (idempotency)."""
        return self._store.find_memory_by_source(message_id, kind)

    # -- working state (§3.3, §9) ------------------------------------------

    def get_session_state(self, session_id: str) -> WorkingState:
        """Load current working state (empty state if none was stored)."""
        row = self._store.get_working_state(session_id)
        return WorkingState(**row) if row else WorkingState()

    def update_session_state(self, session_id: str, state: WorkingState) -> None:
        """Replace ephemeral working state for a session."""
        self._store.upsert_working_state(
            session_id,
            {
                "topic": state.topic,
                "active_project": state.active_project,
                "unresolved_question": state.unresolved_question,
                "near_term_plan": state.near_term_plan,
                "recent_context": state.recent_context,
            },
            self._now(),
        )

    # -- extraction at a session boundary (§5.2–§5.3) ----------------------

    def extract_session(self, session_id: str) -> list[str]:
        """Create provenance-backed episodes (and a reflection) for a session."""
        return extract.extract_session(self, session_id)

    def recall(self, query: str, limit: int = 5) -> list[MemoryResult]:
        """Return relevant memories with source metadata (§9)."""
        return retrieval.recall(
            self._store, query, limit, now=self._now(), embedder=self._embedder
        )

    def rebuild_index(self) -> None:
        """Rebuild the keyword index from stored memories (§6.1)."""
        retrieval.rebuild_index(self._store)

    def rebuild_semantic_index(self) -> int:
        """Rebuild the optional embedding side index; return indexed count."""
        if self._embedder is None:
            return 0
        return retrieval.rebuild_semantic_index(
            self._store, self._embedder, self._now()
        )

    def supersede(self, old_id: str, new_id: str) -> None:
        """Mark an old fact superseded without deleting or rewriting it (§4.5)."""
        writer.supersede(self._store, old_id, new_id)

    _WHEN_STATUS = {"now": "active", "previously": "superseded", "all": None}

    def facts(
        self, subject: str | None = None, when: str = "now"
    ) -> list[MemoryRecord]:
        """Facts for a subject: current (``now``) or superseded (``previously``)."""
        if when not in self._WHEN_STATUS:
            raise ValueError(
                f"invalid when {when!r}; expected one of {tuple(self._WHEN_STATUS)}"
            )
        return self._store.query_facts(subject, self._WHEN_STATUS[when])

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
