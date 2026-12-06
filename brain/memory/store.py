"""SQLite storage for the message archive: connection, schema, migrations,
backup and export (MEMORY.md §4, Phase 0).

Standard-library ``sqlite3`` only, one local file. The archive is append-only:
nothing here deletes message rows, so trimming the in-memory prompt history
can never lose archive records.
"""

import sqlite3
from pathlib import Path

from brain.memory.models import MessageRecord, SessionRecord

# Bump when a migration is added; each entry upgrades v(n) -> v(n+1).
SCHEMA_VERSION = 1

_MIGRATIONS: dict[int, list[str]] = {
    1: [
        """
        CREATE TABLE IF NOT EXISTS sessions (
            id         TEXT PRIMARY KEY,
            started_at TEXT NOT NULL,
            ended_at   TEXT,
            title      TEXT
        )
        """,
        """
        CREATE TABLE IF NOT EXISTS messages (
            id         TEXT PRIMARY KEY,
            session_id TEXT NOT NULL REFERENCES sessions(id),
            role       TEXT NOT NULL CHECK (role IN ('user', 'assistant', 'system')),
            content    TEXT NOT NULL,
            created_at TEXT NOT NULL,
            sequence   INTEGER NOT NULL,
            UNIQUE (session_id, sequence)
        )
        """,
        "CREATE INDEX IF NOT EXISTS idx_messages_session ON messages(session_id, sequence)",
    ],
}


class Store:
    """Owns one ``sqlite3`` connection and brings it to the current schema."""

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._conn = sqlite3.connect(self.path)
        self._conn.row_factory = sqlite3.Row
        self._conn.execute("PRAGMA foreign_keys = ON")
        self._migrate()

    # -- schema ------------------------------------------------------------

    def _migrate(self) -> None:
        current = self._conn.execute("PRAGMA user_version").fetchone()[0]
        for version in range(current + 1, SCHEMA_VERSION + 1):
            with self._conn:
                for statement in _MIGRATIONS[version]:
                    self._conn.execute(statement)
                self._conn.execute(f"PRAGMA user_version = {version}")

    # -- sessions ----------------------------------------------------------

    def ensure_session(self, session_id: str, started_at: str) -> None:
        """Insert the session row on first use; no-op if it already exists."""
        with self._conn:
            self._conn.execute(
                "INSERT OR IGNORE INTO sessions (id, started_at) VALUES (?, ?)",
                (session_id, started_at),
            )

    def get_session(self, session_id: str) -> SessionRecord | None:
        row = self._conn.execute(
            "SELECT id, started_at, ended_at, title FROM sessions WHERE id = ?",
            (session_id,),
        ).fetchone()
        return SessionRecord(**dict(row)) if row else None

    # -- messages ----------------------------------------------------------

    def next_sequence(self, session_id: str) -> int:
        row = self._conn.execute(
            "SELECT COALESCE(MAX(sequence), 0) FROM messages WHERE session_id = ?",
            (session_id,),
        ).fetchone()
        return row[0] + 1

    def append_message(self, record: MessageRecord) -> None:
        with self._conn:
            self._conn.execute(
                "INSERT INTO messages "
                "(id, session_id, role, content, created_at, sequence) "
                "VALUES (?, ?, ?, ?, ?, ?)",
                (
                    record.id,
                    record.session_id,
                    record.role,
                    record.content,
                    record.created_at,
                    record.sequence,
                ),
            )

    def get_messages(self, session_id: str) -> list[MessageRecord]:
        rows = self._conn.execute(
            "SELECT id, session_id, role, content, created_at, sequence "
            "FROM messages WHERE session_id = ? ORDER BY sequence",
            (session_id,),
        ).fetchall()
        return [MessageRecord(**dict(row)) for row in rows]

    # -- maintenance -------------------------------------------------------

    def backup(self, dest: str | Path) -> None:
        """Consistent copy via SQLite's online backup API."""
        dest = Path(dest)
        dest.parent.mkdir(parents=True, exist_ok=True)
        with sqlite3.connect(dest) as target:
            self._conn.backup(target)

    def export_dict(self) -> dict:
        """Portable full-archive dump (sessions + messages)."""
        sessions = [
            dict(r)
            for r in self._conn.execute(
                "SELECT id, started_at, ended_at, title FROM sessions ORDER BY id"
            )
        ]
        messages = [
            dict(r)
            for r in self._conn.execute(
                "SELECT id, session_id, role, content, created_at, sequence "
                "FROM messages ORDER BY session_id, sequence"
            )
        ]
        return {
            "schema_version": SCHEMA_VERSION,
            "sessions": sessions,
            "messages": messages,
        }

    def close(self) -> None:
        self._conn.close()

    def __enter__(self) -> "Store":
        return self

    def __exit__(self, *exc) -> None:
        self.close()
