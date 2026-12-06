"""SQLite storage for the message archive: connection, schema, migrations,
backup and export (MEMORY.md §4, Phase 0).

Standard-library ``sqlite3`` only, one local file. The archive is append-only:
nothing here deletes message rows, so trimming the in-memory prompt history
can never lose archive records.
"""

import sqlite3
from pathlib import Path

from brain.memory.models import MemoryRecord, MemorySource, MessageRecord, SessionRecord

# Bump when a migration is added; each entry upgrades v(n) -> v(n+1).
SCHEMA_VERSION = 6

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
    2: [
        """
        CREATE TABLE IF NOT EXISTS memories (
            id               TEXT PRIMARY KEY,
            kind             TEXT NOT NULL CHECK (
                kind IN ('episode', 'fact', 'reflection', 'open_loop')),
            content          TEXT NOT NULL,
            subject          TEXT,
            confidence       TEXT NOT NULL CHECK (
                confidence IN ('explicit', 'observed', 'inferred', 'uncertain')),
            status           TEXT NOT NULL CHECK (
                status IN ('active', 'superseded', 'disputed', 'archived')),
            recorded_at      TEXT NOT NULL,
            valid_from       TEXT,
            valid_until      TEXT,
            importance       INTEGER NOT NULL DEFAULT 3,
            last_recalled_at TEXT
        )
        """,
        """
        CREATE TABLE IF NOT EXISTS memory_sources (
            memory_id      TEXT NOT NULL REFERENCES memories(id),
            message_id     TEXT NOT NULL REFERENCES messages(id),
            role_at_source TEXT NOT NULL,
            evidence_note  TEXT,
            PRIMARY KEY (memory_id, message_id)
        )
        """,
        "CREATE INDEX IF NOT EXISTS idx_memories_kind ON memories(kind, status)",
        "CREATE INDEX IF NOT EXISTS idx_memory_sources_message "
        "ON memory_sources(message_id)",
    ],
    3: [
        """
        CREATE VIRTUAL TABLE IF NOT EXISTS memory_fts USING fts5(
            content, subject,
            content='memories',
            content_rowid='rowid'
        )
        """,
        """
        CREATE TRIGGER IF NOT EXISTS memories_ai AFTER INSERT ON memories BEGIN
            INSERT INTO memory_fts(rowid, content, subject)
            VALUES (new.rowid, new.content, new.subject);
        END
        """,
        """
        CREATE TRIGGER IF NOT EXISTS memories_ad AFTER DELETE ON memories BEGIN
            INSERT INTO memory_fts(memory_fts, rowid, content, subject)
            VALUES ('delete', old.rowid, old.content, old.subject);
        END
        """,
        """
        CREATE TRIGGER IF NOT EXISTS memories_au
        AFTER UPDATE OF content, subject ON memories BEGIN
            INSERT INTO memory_fts(memory_fts, rowid, content, subject)
            VALUES ('delete', old.rowid, old.content, old.subject);
            INSERT INTO memory_fts(rowid, content, subject)
            VALUES (new.rowid, new.content, new.subject);
        END
        """,
        "INSERT INTO memory_fts(memory_fts) VALUES ('rebuild')",
    ],
    4: [
        """
        CREATE TABLE IF NOT EXISTS memory_embeddings (
            memory_id  TEXT PRIMARY KEY REFERENCES memories(id),
            vector     BLOB NOT NULL,
            dim        INTEGER NOT NULL,
            updated_at TEXT NOT NULL
        )
        """,
    ],
    5: [
        """
        CREATE TABLE IF NOT EXISTS memory_links (
            memory_id        TEXT NOT NULL REFERENCES memories(id),
            linked_memory_id TEXT NOT NULL REFERENCES memories(id),
            relation         TEXT NOT NULL,
            PRIMARY KEY (memory_id, linked_memory_id, relation)
        )
        """,
        "CREATE INDEX IF NOT EXISTS idx_memory_links_linked "
        "ON memory_links(linked_memory_id)",
    ],
    6: [
        """
        CREATE TABLE IF NOT EXISTS working_state (
            session_id          TEXT PRIMARY KEY,
            topic               TEXT,
            active_project      TEXT,
            unresolved_question TEXT,
            near_term_plan      TEXT,
            recent_context      TEXT,
            updated_at          TEXT NOT NULL
        )
        """,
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

    def get_message(self, message_id: str) -> MessageRecord | None:
        row = self._conn.execute(
            "SELECT id, session_id, role, content, created_at, sequence "
            "FROM messages WHERE id = ?",
            (message_id,),
        ).fetchone()
        return MessageRecord(**dict(row)) if row else None

    # -- derived memories --------------------------------------------------

    _MEMORY_COLUMNS = (
        "id, kind, content, subject, confidence, status, recorded_at, "
        "valid_from, valid_until, importance, last_recalled_at"
    )

    def insert_memory(
        self,
        record: MemoryRecord,
        sources: list[MemorySource],
        links: list[tuple[str, str]] | None = None,
    ) -> None:
        """Append one derived memory, its provenance, and any links atomically."""
        with self._conn:
            self._conn.execute(
                "INSERT INTO memories "
                "(id, kind, content, subject, confidence, status, recorded_at, "
                "valid_from, valid_until, importance, last_recalled_at) "
                "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (
                    record.id,
                    record.kind,
                    record.content,
                    record.subject,
                    record.confidence,
                    record.status,
                    record.recorded_at,
                    record.valid_from,
                    record.valid_until,
                    record.importance,
                    record.last_recalled_at,
                ),
            )
            self._conn.executemany(
                "INSERT INTO memory_sources "
                "(memory_id, message_id, role_at_source, evidence_note) "
                "VALUES (?, ?, ?, ?)",
                [
                    (record.id, s.message_id, s.role_at_source, s.evidence_note)
                    for s in sources
                ],
            )
            if links:
                self._conn.executemany(
                    "INSERT INTO memory_links "
                    "(memory_id, linked_memory_id, relation) VALUES (?, ?, ?)",
                    [(record.id, linked_id, relation) for linked_id, relation in links],
                )

    def add_memory_sources(self, memory_id: str, sources: list[MemorySource]) -> None:
        """Append provenance to an existing memory, ignoring pairs already stored.

        ``(memory_id, message_id)`` is the ``memory_sources`` primary key, so
        re-processing the same message confirms the fact without adding a
        duplicate source row.
        """
        with self._conn:
            self._conn.executemany(
                "INSERT OR IGNORE INTO memory_sources "
                "(memory_id, message_id, role_at_source, evidence_note) "
                "VALUES (?, ?, ?, ?)",
                [
                    (memory_id, s.message_id, s.role_at_source, s.evidence_note)
                    for s in sources
                ],
            )

    def get_memory(self, memory_id: str) -> MemoryRecord | None:
        row = self._conn.execute(
            f"SELECT {self._MEMORY_COLUMNS} FROM memories WHERE id = ?",
            (memory_id,),
        ).fetchone()
        return MemoryRecord(**dict(row)) if row else None

    def get_memory_sources(self, memory_id: str) -> list[MemorySource]:
        # Join the archive so each source also carries the session it came from;
        # labels read ``session-<id>/msg-<id>`` in the prompt (§7).
        rows = self._conn.execute(
            "SELECT s.message_id, m.session_id, "
            "s.role_at_source, s.evidence_note "
            "FROM memory_sources s JOIN messages m ON m.id = s.message_id "
            "WHERE s.memory_id = ? ORDER BY s.rowid",
            (memory_id,),
        ).fetchall()
        return [MemorySource(**dict(row)) for row in rows]

    def get_linked_memory_ids(self, memory_id: str) -> list[str]:
        rows = self._conn.execute(
            "SELECT linked_memory_id FROM memory_links "
            "WHERE memory_id = ? ORDER BY rowid",
            (memory_id,),
        ).fetchall()
        return [row["linked_memory_id"] for row in rows]

    def find_memory_by_source(self, message_id: str, kind: str) -> MemoryRecord | None:
        """A memory of ``kind`` already citing ``message_id`` (idempotent writes)."""
        row = self._conn.execute(
            f"SELECT m.{self._MEMORY_COLUMNS.replace(', ', ', m.')} "
            "FROM memories m JOIN memory_sources s ON s.memory_id = m.id "
            "WHERE s.message_id = ? AND m.kind = ? LIMIT 1",
            (message_id, kind),
        ).fetchone()
        return MemoryRecord(**dict(row)) if row else None

    # -- working state (§3.3, §9) -----------------------------------------

    def get_working_state(self, session_id: str) -> dict | None:
        row = self._conn.execute(
            "SELECT topic, active_project, unresolved_question, "
            "near_term_plan, recent_context, updated_at "
            "FROM working_state WHERE session_id = ?",
            (session_id,),
        ).fetchone()
        return dict(row) if row else None

    def upsert_working_state(
        self, session_id: str, values: dict, updated_at: str
    ) -> None:
        with self._conn:
            self._conn.execute(
                "INSERT INTO working_state "
                "(session_id, topic, active_project, unresolved_question, "
                "near_term_plan, recent_context, updated_at) "
                "VALUES (?, ?, ?, ?, ?, ?, ?) "
                "ON CONFLICT(session_id) DO UPDATE SET "
                "topic = excluded.topic, "
                "active_project = excluded.active_project, "
                "unresolved_question = excluded.unresolved_question, "
                "near_term_plan = excluded.near_term_plan, "
                "recent_context = excluded.recent_context, "
                "updated_at = excluded.updated_at",
                (
                    session_id,
                    values.get("topic"),
                    values.get("active_project"),
                    values.get("unresolved_question"),
                    values.get("near_term_plan"),
                    values.get("recent_context"),
                    updated_at,
                ),
            )

    # -- full-text index ---------------------------------------------------

    def rebuild_memory_fts(self) -> None:
        """Rebuild the FTS index from the stored memories (§6.1)."""
        with self._conn:
            self._conn.execute("INSERT INTO memory_fts(memory_fts) VALUES ('rebuild')")

    def search_memory_fts(
        self,
        match: str,
        limit: int,
        *,
        exclude_statuses: tuple[str, ...] = ("superseded", "archived"),
    ) -> list[tuple[MemoryRecord, float]]:
        """Return ``(memory, bm25)`` pairs, best match first.

        Superseded/archived records are excluded by default so recall never
        presents an old version as current (§4.5, §6.2).
        """
        status_sql = ""
        status_params: tuple[str, ...] = ()
        if exclude_statuses:
            placeholders = ", ".join("?" for _ in exclude_statuses)
            status_sql = f" AND m.status NOT IN ({placeholders})"
            status_params = tuple(exclude_statuses)
        rows = self._conn.execute(
            "SELECT m.id, m.kind, m.content, m.subject, m.confidence, m.status, "
            "m.recorded_at, m.valid_from, m.valid_until, m.importance, "
            "m.last_recalled_at, bm25(memory_fts) AS rank "
            "FROM memory_fts JOIN memories m ON m.rowid = memory_fts.rowid "
            f"WHERE memory_fts MATCH ?{status_sql} ORDER BY rank LIMIT ?",
            (match, *status_params, limit),
        ).fetchall()
        return [
            (
                MemoryRecord(**{key: row[key] for key in row.keys() if key != "rank"}),
                row["rank"],
            )
            for row in rows
        ]

    def search_memory_like(
        self,
        terms: list[str],
        limit: int,
        *,
        exclude_statuses: tuple[str, ...] = ("superseded", "archived"),
    ) -> list[MemoryRecord]:
        """Substring fallback for languages FTS5 does not tokenize (§6.1)."""
        if not terms:
            return []
        clauses = " OR ".join("m.content LIKE ?" for _ in terms)
        status_sql = ""
        status_params: tuple[str, ...] = ()
        if exclude_statuses:
            placeholders = ", ".join("?" for _ in exclude_statuses)
            status_sql = f" AND m.status NOT IN ({placeholders})"
            status_params = tuple(exclude_statuses)
        rows = self._conn.execute(
            f"SELECT {self._MEMORY_COLUMNS} FROM memories m "
            f"WHERE ({clauses}){status_sql} ORDER BY m.rowid LIMIT ?",
            (*[f"%{term}%" for term in terms], *status_params, limit),
        ).fetchall()
        return [MemoryRecord(**dict(row)) for row in rows]

    def touch_recalled(self, memory_id: str, at: str) -> None:
        with self._conn:
            self._conn.execute(
                "UPDATE memories SET last_recalled_at = ? WHERE id = ?",
                (at, memory_id),
            )

    # -- semantic side index -----------------------------------------------

    def all_memories(self) -> list[MemoryRecord]:
        rows = self._conn.execute(
            f"SELECT {self._MEMORY_COLUMNS} FROM memories ORDER BY rowid"
        ).fetchall()
        return [MemoryRecord(**dict(row)) for row in rows]

    def upsert_embedding(
        self, memory_id: str, vector: bytes, dim: int, updated_at: str
    ) -> None:
        with self._conn:
            self._conn.execute(
                "INSERT INTO memory_embeddings (memory_id, vector, dim, updated_at) "
                "VALUES (?, ?, ?, ?) "
                "ON CONFLICT(memory_id) DO UPDATE SET "
                "vector = excluded.vector, dim = excluded.dim, "
                "updated_at = excluded.updated_at",
                (memory_id, vector, dim, updated_at),
            )

    def clear_embeddings(self) -> None:
        with self._conn:
            self._conn.execute("DELETE FROM memory_embeddings")

    def all_embeddings(self) -> list[tuple[str, bytes, int]]:
        rows = self._conn.execute(
            "SELECT memory_id, vector, dim FROM memory_embeddings"
        ).fetchall()
        return [(row["memory_id"], row["vector"], row["dim"]) for row in rows]

    def mark_superseded(
        self, memory_id: str, *, valid_until: str | None = None
    ) -> None:
        """Mark a memory superseded, preserving its content and provenance."""
        with self._conn:
            if valid_until is None:
                self._conn.execute(
                    "UPDATE memories SET status = 'superseded' WHERE id = ?",
                    (memory_id,),
                )
            else:
                self._conn.execute(
                    "UPDATE memories SET status = 'superseded', "
                    "valid_until = COALESCE(valid_until, ?) WHERE id = ?",
                    (valid_until, memory_id),
                )

    @staticmethod
    def _normalize_content(text: str) -> str:
        return " ".join(text.split()).lower()

    def find_duplicate_fact(
        self, subject: str | None, confidence: str, content: str
    ) -> MemoryRecord | None:
        """An active fact with the same subject, confidence, and content."""
        target = self._normalize_content(content)
        rows = self._conn.execute(
            f"SELECT {self._MEMORY_COLUMNS} FROM memories "
            "WHERE kind = 'fact' AND status = 'active' "
            "AND confidence = ? AND subject IS ? ORDER BY rowid",
            (confidence, subject),
        ).fetchall()
        for row in rows:
            if self._normalize_content(row["content"]) == target:
                return MemoryRecord(**dict(row))
        return None

    def query_facts(
        self, subject: str | None, status: str | None
    ) -> list[MemoryRecord]:
        clauses = ["kind = 'fact'"]
        params: list[str] = []
        if subject is not None:
            clauses.append("subject = ?")
            params.append(subject)
        if status is not None:
            clauses.append("status = ?")
            params.append(status)
        rows = self._conn.execute(
            f"SELECT {self._MEMORY_COLUMNS} FROM memories "
            f"WHERE {' AND '.join(clauses)} "
            "ORDER BY COALESCE(valid_from, recorded_at), rowid",
            params,
        ).fetchall()
        return [MemoryRecord(**dict(row)) for row in rows]

    # -- maintenance -------------------------------------------------------

    def backup(self, dest: str | Path) -> None:
        """Consistent copy via SQLite's online backup API."""
        dest = Path(dest)
        dest.parent.mkdir(parents=True, exist_ok=True)
        target = sqlite3.connect(dest)
        try:
            self._conn.backup(target)
        finally:
            target.close()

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
