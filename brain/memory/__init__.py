"""Public entry point for the memory system (Phase 0: archive only).

MEMORY.md §9 keeps the surface small. Only the archive methods exist now;
``remember`` / ``recall`` / working state / ``supersede`` land in later phases.
``Memory`` consumes the ``session`` package's data but never imports it back,
so the dependency direction stays ``session -> memory``.
"""

import uuid
from datetime import datetime, timezone
from pathlib import Path

from brain.memory.models import ROLES, MessageRecord, SessionRecord
from brain.memory.store import Store

__all__ = ["Memory", "MessageRecord", "SessionRecord", "ROLES"]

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
