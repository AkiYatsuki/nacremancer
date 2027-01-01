# Legacy memory implementation (frozen snapshot)

This file preserves the previous, heavier memory implementation for reference.
It is **not** imported by the running code. The live implementation is the small
`remember` / `recall` module under `brain/memory/`.

- Frozen at: HEAD `7c0bd01` (before the lightweight rewrite)
- Design spec for that version: `brain/memory/archive/MEMORY.md`
- Why it was replaced: see `brain/memory/MEMORY.md` and `brain/memory/AGENTS.md`

The files below are the HEAD versions. Three modules also had uncommitted
work-tree edits when they were removed: `retrieval.py` and `context.py` carried
term-filtering / token-estimation improvements that have been carried forward
into the new implementation; the only unique deleted helper,
`previous_exchange_context`, is included in the appendix.

To inspect the old tests instead:

```sh
git show 7c0bd01:tests/brain/test_memory_store.py
# ... test_memory_{writer,retrieval,temporal,context,session,extract,reflection,embeddings,benchmark}.py
```

## brain/memory/__init__.py

```python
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
```

## brain/memory/__main__.py

```python
"""Manual debug commands for the memory store (MEMORY.md §6.2).

Usage::

    python -m brain.memory recall "Rocinante" --limit 5
    python -m brain.memory rebuild-index

The ``recall`` command prints each memory with its provenance so you can see
exactly what would be injected into the prompt.
"""

import argparse
import sys
from pathlib import Path

from brain.memory import DEFAULT_DB_PATH, Memory
from brain.memory.context import build_recalled_context


def _recall(args) -> int:
    with Memory(Path(args.db)) as memory:
        results = memory.recall(args.query, args.limit)
        if not results:
            print(f"no memories matched {args.query!r}", file=sys.stderr)
            return 1
        for result in results:
            record = result.memory
            print(
                f"[{record.kind} | {record.confidence} | status={record.status} "
                f"| score={result.score:.4f}] {record.id}"
            )
            print(f"  {record.content}")
            for source in result.sources:
                print(f"  <- {source.message_id} ({source.role_at_source})")
        block = build_recalled_context(results)
        if block:
            print("\n--- prompt preview ---")
            print(block)
    return 0


def _rebuild(args) -> int:
    with Memory(Path(args.db)) as memory:
        memory.rebuild_index()
    print("index rebuilt")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m brain.memory")
    subparsers = parser.add_subparsers(dest="command", required=True)

    recall_parser = subparsers.add_parser("recall", help="inspect recall results")
    recall_parser.add_argument("query")
    recall_parser.add_argument("--limit", type=int, default=5)
    recall_parser.add_argument("--db", default=str(DEFAULT_DB_PATH))
    recall_parser.set_defaults(handler=_recall)

    rebuild_parser = subparsers.add_parser(
        "rebuild-index", help="rebuild the FTS index from stored memories"
    )
    rebuild_parser.add_argument("--db", default=str(DEFAULT_DB_PATH))
    rebuild_parser.set_defaults(handler=_rebuild)

    args = parser.parse_args(argv)
    return args.handler(args)


if __name__ == "__main__":
    raise SystemExit(main())
```

## brain/memory/models.py

```python
"""Typed records for the memory system.

Phase 0 models the append-only archive. Later phases add derived memory
records (``memories`` / ``memory_sources``, MEMORY.md §4.2). Keep this module
free of I/O so records can be constructed and compared in tests.
"""

from dataclasses import dataclass

# The single allowed vocabulary for message roles (MEMORY.md §4.2).
ROLES = ("user", "assistant", "system")

# Memory kinds, confidence, and status vocabularies (MEMORY.md §4.2–§4.4).
MEMORY_KINDS = ("episode", "fact", "reflection", "open_loop")
CONFIDENCES = ("explicit", "observed", "inferred", "uncertain")
STATUSES = ("active", "superseded", "disputed", "archived")


@dataclass(frozen=True)
class SessionRecord:
    id: str
    started_at: str
    ended_at: str | None = None
    title: str | None = None


@dataclass(frozen=True)
class MessageRecord:
    id: str
    session_id: str
    role: str
    content: str
    created_at: str
    sequence: int

    def as_dict(self) -> dict:
        """The original ``{"role", "content"}`` shape used by the prompt."""
        return {"role": self.role, "content": self.content}


@dataclass(frozen=True)
class MemorySource:
    """One archived message that supports a derived memory (§4.2)."""

    message_id: str
    role_at_source: str
    evidence_note: str | None = None
    session_id: str = ""


@dataclass(frozen=True)
class MemoryCandidate:
    """A proposed derived memory, validated before it is appended (§5.3)."""

    kind: str
    content: str
    source_message_ids: tuple[str, ...] | list[str]
    source_memory_ids: tuple[str, ...] | list[str] = ()
    subject: str | None = None
    confidence: str = "explicit"
    status: str = "active"
    valid_from: str | None = None
    valid_until: str | None = None
    importance: int = 3
    evidence_note: str | None = None


@dataclass(frozen=True)
class MemoryRecord:
    """A stored derived memory row (§4.2)."""

    id: str
    kind: str
    content: str
    subject: str | None
    confidence: str
    status: str
    recorded_at: str
    valid_from: str | None
    valid_until: str | None
    importance: int
    last_recalled_at: str | None = None

    def as_dict(self) -> dict:
        return {
            "id": self.id,
            "kind": self.kind,
            "content": self.content,
            "subject": self.subject,
            "confidence": self.confidence,
            "status": self.status,
            "recorded_at": self.recorded_at,
            "valid_from": self.valid_from,
            "valid_until": self.valid_until,
            "importance": self.importance,
            "last_recalled_at": self.last_recalled_at,
        }


@dataclass(frozen=True)
class MemoryResult:
    """A retrieved memory plus the sources that justify it (§6.2, §9)."""

    memory: MemoryRecord
    sources: tuple[MemorySource, ...] = ()
    score: float = 0.0

    def as_dict(self) -> dict:
        return {
            "memory": self.memory.as_dict(),
            "sources": [
                {
                    "message_id": s.message_id,
                    "session_id": s.session_id,
                    "role_at_source": s.role_at_source,
                    "evidence_note": s.evidence_note,
                }
                for s in self.sources
            ],
            "score": self.score,
        }
```

## brain/memory/store.py

```python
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
```

## brain/memory/writer.py

```python
"""Candidate validation and append for derived memories (MEMORY.md §5).

Persistence is append-only: a candidate is validated against the archive,
then written together with its ``memory_sources``. Nothing here mutates or
deletes an existing memory row.
"""

import uuid

from brain.memory.models import (
    CONFIDENCES,
    MEMORY_KINDS,
    STATUSES,
    MemoryCandidate,
    MemoryRecord,
    MemorySource,
)
from brain.memory.store import Store


class InvalidMemoryCandidate(ValueError):
    """A candidate failed provenance or vocabulary validation (§4.4, §5.3)."""


def _dedupe(ids) -> list[str]:
    seen: set[str] = set()
    ordered: list[str] = []
    for message_id in ids:
        if message_id not in seen:
            seen.add(message_id)
            ordered.append(message_id)
    return ordered


def validate_candidate(store: Store, candidate: MemoryCandidate) -> list[MemorySource]:
    """Return source records, or raise ``InvalidMemoryCandidate``.

    Every derived memory must cite at least one *existing* archive message
    (§4.4). Kinds, confidence, status, and importance are restricted to the
    documented vocabularies.
    """
    if candidate.kind not in MEMORY_KINDS:
        raise InvalidMemoryCandidate(
            f"invalid kind {candidate.kind!r}; expected one of {MEMORY_KINDS}"
        )
    if candidate.confidence not in CONFIDENCES:
        raise InvalidMemoryCandidate(
            f"invalid confidence {candidate.confidence!r}; "
            f"expected one of {CONFIDENCES}"
        )
    if candidate.status not in STATUSES:
        raise InvalidMemoryCandidate(
            f"invalid status {candidate.status!r}; expected one of {STATUSES}"
        )
    if not isinstance(candidate.content, str) or not candidate.content.strip():
        raise InvalidMemoryCandidate("memory content must be non-empty text")
    if not isinstance(candidate.importance, int) or not 1 <= candidate.importance <= 5:
        raise InvalidMemoryCandidate("importance must be an integer in 1..5")

    raw_ids = candidate.source_message_ids
    if not isinstance(raw_ids, (list, tuple)) or not raw_ids:
        raise InvalidMemoryCandidate(
            "every derived memory must cite at least one source message"
        )

    sources: list[MemorySource] = []
    for message_id in _dedupe(raw_ids):
        message = store.get_message(message_id)
        if message is None:
            raise InvalidMemoryCandidate(f"unknown source message {message_id!r}")
        sources.append(
            MemorySource(
                message_id=message.id,
                role_at_source=message.role,
                evidence_note=candidate.evidence_note,
                session_id=message.session_id,
            )
        )
    return sources


def validate_reflection_links(
    store: Store, candidate: MemoryCandidate
) -> list[tuple[str, str]]:
    """Reflections must cite at least two *existing episode* memories (§3.2)."""
    if candidate.kind != "reflection":
        return []
    linked_ids = _dedupe(candidate.source_memory_ids)
    if len(linked_ids) < 2:
        raise InvalidMemoryCandidate(
            "a reflection must cite at least two source episodes"
        )
    links: list[tuple[str, str]] = []
    for memory_id in linked_ids:
        record = store.get_memory(memory_id)
        if record is None:
            raise InvalidMemoryCandidate(f"unknown source memory {memory_id!r}")
        if record.kind != "episode":
            raise InvalidMemoryCandidate(
                f"reflection source {memory_id!r} is {record.kind!r}, not an episode"
            )
        links.append((memory_id, "supports"))
    return links


def append_memory(
    store: Store,
    candidate: MemoryCandidate,
    recorded_at: str,
    *,
    memory_id: str | None = None,
) -> str:
    """Validate ``candidate``, append it with provenance, return its id."""
    sources = validate_candidate(store, candidate)
    links = validate_reflection_links(store, candidate)

    # Explicit duplicate policy (§4.5): an active fact with the same subject,
    # confidence, and normalized content is the same fact. A later statement
    # *confirms* it, so keep the existing row and append the new provenance
    # instead of dropping it. Conflicting facts are NOT merged.
    if candidate.kind == "fact":
        duplicate = store.find_duplicate_fact(
            candidate.subject, candidate.confidence, candidate.content
        )
        if duplicate is not None:
            store.add_memory_sources(duplicate.id, sources)
            return duplicate.id

    record = MemoryRecord(
        id=memory_id or uuid.uuid4().hex,
        kind=candidate.kind,
        content=candidate.content.strip(),
        subject=candidate.subject,
        confidence=candidate.confidence,
        status=candidate.status,
        recorded_at=recorded_at,
        valid_from=candidate.valid_from,
        valid_until=candidate.valid_until,
        importance=candidate.importance,
        last_recalled_at=None,
    )
    store.insert_memory(record, sources, links)
    return record.id


def supersede(store: Store, old_id: str, new_id: str) -> None:
    """Mark ``old_id`` superseded by ``new_id`` without deleting or rewriting."""
    if old_id == new_id:
        raise ValueError("a memory cannot supersede itself")
    old = store.get_memory(old_id)
    if old is None:
        raise ValueError(f"unknown memory {old_id!r}")
    new = store.get_memory(new_id)
    if new is None:
        raise ValueError(f"unknown memory {new_id!r}")
    store.mark_superseded(old_id, valid_until=new.valid_from)
```

## brain/memory/extract.py

```python
"""Session-boundary candidate extraction (MEMORY.md §5.2–§5.3).

v0.1 uses a deterministic salience gate instead of an LLM extraction call:
substantive user statements become ``episode`` memories that cite the exact
archived message(s) they came from. When a session contributes at least two
new episodes, one ``reflection`` links them. A structured LLM extractor can
replace ``propose_episodes`` later without changing the validated write path.
"""

import re

from brain.memory.models import MemoryCandidate, MessageRecord

MIN_EPISODE_CHARS = 32  # Latin-script default; see min_episode_chars()
CJK_MIN_EPISODE_CHARS = 12  # CJK packs ~2.5x the meaning per character
CJK_DOMINANT_SHARE = 0.3
MAX_EPISODE_CHARS = 400
MAX_REFLECTION_TOPIC_CHARS = 60

# Han, kana, hangul: scripts where one character carries roughly a word.
_CJK = re.compile(r"[\u3040-\u30ff\u3400-\u4dbf\u4e00-\u9fff\uac00-\ud7af\uf900-\ufaff]")


def min_episode_chars(text: str, *, min_chars: int = MIN_EPISODE_CHARS) -> int:
    """Salience threshold for ``text``, scaled down for CJK-dominant writing.

    ``len()`` counts characters, so a flat 32 is one sentence in English
    (~6 words) but a paragraph in Chinese (~12 words). Ordinary Chinese turns
    run 12-16 characters, so a flat gate drops every one of them.
    """
    visible = sum(1 for char in text if not char.isspace())
    if not visible:
        return min_chars
    dense = len(_CJK.findall(text))
    if dense / visible < CJK_DOMINANT_SHARE:
        return min_chars
    return min(CJK_MIN_EPISODE_CHARS, min_chars)


def _short(text: str, limit: int) -> str:
    text = " ".join(text.split())
    return text if len(text) <= limit else text[: limit - 1].rstrip() + "…"


def propose_episodes(
    messages: list[MessageRecord], *, min_chars: int = MIN_EPISODE_CHARS
) -> list[MemoryCandidate]:
    """Salience gate: substantive user turns become provenance-backed episodes.

    Each candidate cites the user message and, when present, the assistant
    reply that follows it. Short or assistant-only turns are ignored.
    """
    candidates: list[MemoryCandidate] = []
    for index, message in enumerate(messages):
        if message.role != "user":
            continue
        text = message.content.strip()
        if len(text) < min_episode_chars(text, min_chars=min_chars):
            continue

        source_ids = [message.id]
        for following in messages[index + 1 :]:
            if following.role == "assistant":
                source_ids.append(following.id)
                break
            if following.role == "user":
                break

        candidates.append(
            MemoryCandidate(
                kind="episode",
                content=_short(text, MAX_EPISODE_CHARS),
                source_message_ids=source_ids,
                confidence="observed",
            )
        )
    return candidates


def propose_reflection(
    episodes: list, source_message_ids: list[str]
) -> MemoryCandidate | None:
    """Aggregate >=2 episodes into one observed reflection (never a fact)."""
    if len(episodes) < 2 or not source_message_ids:
        return None
    topics = "; ".join(
        _short(episode.content, MAX_REFLECTION_TOPIC_CHARS) for episode in episodes[:3]
    )
    return MemoryCandidate(
        kind="reflection",
        content=f"This session covered {len(episodes)} durable topics: {topics}.",
        source_message_ids=source_message_ids,
        source_memory_ids=[episode.id for episode in episodes],
        confidence="inferred",
    )


def extract_session(
    memory, session_id: str, *, min_chars: int = MIN_EPISODE_CHARS
) -> list[str]:
    """Extract episodes (and one reflection) for a finished session.

    Idempotent: messages already covered by an episode are skipped, so calling
    this more than once does not duplicate memories.
    """
    messages = memory.get_messages(session_id)
    created: list[str] = []

    for candidate in propose_episodes(messages, min_chars=min_chars):
        already_covered = any(
            memory.find_memory_for_source(message_id, "episode")
            for message_id in candidate.source_message_ids
        )
        if not already_covered:
            created.append(memory.remember(candidate))

    episodes = [memory.get_memory(memory_id) for memory_id in created]
    episodes = [episode for episode in episodes if episode is not None]
    if len(episodes) >= 2:
        source_ids: set[str] = set()
        for episode in episodes:
            source_ids.update(
                source.message_id for source in memory.get_memory_sources(episode.id)
            )
        reflection = propose_reflection(episodes, sorted(source_ids))
        if reflection is not None:
            memory.remember(reflection)

    return created
```

## brain/memory/retrieval.py

```python
"""Retrieval over derived memories (MEMORY.md §6.1–§6.3).

Keyword recall uses SQLite FTS5 only. A local embedding side index is
*optional*: when an embedder is supplied and the index is built, semantic
neighbours are fused with keyword hits via reciprocal-rank fusion. With no
embedder, or an empty index, recall degrades cleanly to FTS5.
"""

import hashlib
import math
import re
import struct
from typing import Protocol

from brain.memory.models import MemoryRecord, MemoryResult
from brain.memory.store import Store

_WORD = re.compile(r"\w+", re.UNICODE)
_CJK = re.compile(r"[\u3400-\u9fff\uf900-\ufaff]+")

# Common English function words add noise to an OR-query (they match nearly
# every memory). Dropping them keeps keyword recall precise; content words
# and CJK tokens pass through unchanged.
_STOPWORDS = frozenset(
    "a an and are as at be been by did do does for from how i in is it its "
    "me my of on or our she that the their them they this those to us was we "
    "were what when where which who why you your".split()
)

# Reciprocal-rank-fusion constant (§6.2): dampens the weight of deep ranks.
_RRF_K = 60

# Below this cosine similarity, a semantic neighbour is treated as noise so
# recall can abstain instead of returning a false memory (§2.6).
MIN_SEMANTIC_SIMILARITY = 0.3


class Embedder(Protocol):
    """Minimal local embedder interface; any object with ``embed`` qualifies."""

    def embed(self, text: str) -> list[float]: ...


class HashingEmbedder:
    """Dependency-free local embedder: stable feature hashing of word tokens.

    It is not a full semantic model, but it runs offline with no extra
    dependency and gives a real, rebuildable vector index to benchmark
    against keyword recall. A stronger local model can be plugged in via the
    same ``Embedder`` shape (see :class:`OllamaEmbedder`).
    """

    def __init__(self, dim: int = 256) -> None:
        self.dim = dim

    def embed(self, text: str) -> list[float]:
        vector = [0.0] * self.dim
        for token in _WORD.findall((text or "").lower()):
            if token in _STOPWORDS:
                continue
            digest = hashlib.blake2b(token.encode("utf-8"), digest_size=8).digest()
            value = int.from_bytes(digest, "big")
            index = value % self.dim
            sign = 1.0 if (value >> 1) & 1 else -1.0
            vector[index] += sign
        return _normalize(vector)


class OllamaEmbedder:
    """Optional real local embedding model served by Ollama (§6.3).

    ``ollama`` is already a project dependency; it is imported lazily so the
    memory package still imports cleanly where Ollama is absent. Any failure
    is treated as "no embeddings" by :func:`recall`, which falls back to FTS5.
    """

    def __init__(self, model: str = "nomic-embed-text") -> None:
        self.model = model

    def embed(self, text: str) -> list[float]:
        import ollama

        response = ollama.embeddings(model=self.model, prompt=text)
        return [float(value) for value in response["embedding"]]


def _cjk_terms(query: str) -> list[str]:
    """CJK runs need a substring fallback: FTS5 does not split them (§6.1)."""
    return _CJK.findall(query or "")


def _fts_query(query: str) -> str:
    """Turn free text into a safe FTS5 OR-query."""
    words = [
        word for word in _WORD.findall(query or "") if word.lower() not in _STOPWORDS
    ]
    return " OR ".join(f'"{word}"' for word in words)


def _normalize(vector: list[float]) -> list[float]:
    norm = math.sqrt(sum(value * value for value in vector))
    if not norm:
        return vector
    return [value / norm for value in vector]


def _pack(vector: list[float]) -> bytes:
    return struct.pack(f"<{len(vector)}f", *vector)


def _unpack(blob: bytes, dim: int) -> list[float]:
    return list(struct.unpack(f"<{dim}f", blob))


# -- keyword index ---------------------------------------------------------


def rebuild_index(store: Store) -> None:
    """Rebuild the keyword index from the stored memory rows."""
    store.rebuild_memory_fts()


# -- semantic side index ---------------------------------------------------


def _embed_text(embedder: Embedder, record) -> list[float]:
    text = (
        record.content if not record.subject else f"{record.content} {record.subject}"
    )
    return _normalize(embedder.embed(text))


def index_memory_embedding(
    store: Store, memory_id: str, embedder: Embedder, updated_at: str
) -> bool:
    """Embed one stored memory into the side index. Returns success."""
    record = store.get_memory(memory_id)
    if record is None:
        return False
    vector = _embed_text(embedder, record)
    if not vector:
        return False
    store.upsert_embedding(memory_id, _pack(vector), len(vector), updated_at)
    return True


def rebuild_semantic_index(store: Store, embedder: Embedder, updated_at: str) -> int:
    """Rebuild the embedding side index from stored memories; return count."""
    records = store.all_memories()
    store.clear_embeddings()
    indexed = 0
    for record in records:
        vector = _embed_text(embedder, record)
        if not vector:
            continue
        store.upsert_embedding(record.id, _pack(vector), len(vector), updated_at)
        indexed += 1
    return indexed


def _search_semantic(
    store: Store,
    query: str,
    embedder: Embedder,
    limit: int,
    *,
    min_similarity: float = MIN_SEMANTIC_SIMILARITY,
) -> list[MemoryResult]:
    query_vector = _normalize(embedder.embed(query))
    if not query_vector:
        return []

    scored: list[tuple[float, MemoryRecord]] = []
    for memory_id, blob, dim in store.all_embeddings():
        vector = _unpack(blob, dim)
        if len(vector) != len(query_vector):
            continue
        similarity = sum(a * b for a, b in zip(query_vector, vector))
        record = store.get_memory(memory_id)
        if (
            record is not None
            and record.status not in ("superseded", "archived")
            and similarity >= min_similarity
        ):
            scored.append((similarity, record))

    scored.sort(key=lambda item: item[0], reverse=True)
    return [
        MemoryResult(
            memory=record,
            sources=tuple(store.get_memory_sources(record.id)),
            score=similarity,
        )
        for similarity, record in scored[:limit]
    ]


# -- public recall ---------------------------------------------------------


def recall(
    store: Store,
    query: str,
    limit: int = 5,
    *,
    now: str | None = None,
    embedder: Embedder | None = None,
) -> list[MemoryResult]:
    """Return relevant memories, fusing keyword and optional semantic hits."""
    if limit <= 0:
        return []

    keyword: list[tuple[MemoryRecord, float]] = []
    match = _fts_query(query)
    if match:
        keyword = store.search_memory_fts(match, limit)

    semantic: list[MemoryResult] = []
    if embedder is not None:
        try:
            semantic = _search_semantic(store, query, embedder, limit)
        except Exception:
            # Optional path: any embedder/index failure degrades to keyword.
            semantic = []

    # Multilingual fallback for scripts FTS5 cannot tokenize (e.g. CJK).
    like_records = store.search_memory_like(_cjk_terms(query), limit)

    if not keyword and not semantic and not like_records:
        return []

    scores: dict[str, float] = {}
    records: dict[str, MemoryRecord] = {}
    for rank, (record, _rank) in enumerate(keyword):
        records[record.id] = record
        scores[record.id] = scores.get(record.id, 0.0) + 1.0 / (_RRF_K + rank + 1)
    for rank, result in enumerate(semantic):
        record = result.memory
        records[record.id] = record
        scores[record.id] = scores.get(record.id, 0.0) + 1.0 / (_RRF_K + rank + 1)
    for rank, record in enumerate(like_records):
        records[record.id] = record
        scores[record.id] = scores.get(record.id, 0.0) + 1.0 / (_RRF_K + rank + 1)

    ordered = sorted(scores, key=lambda memory_id: scores[memory_id], reverse=True)[
        :limit
    ]
    results = [
        MemoryResult(
            memory=records[memory_id],
            sources=tuple(store.get_memory_sources(memory_id)),
            score=scores[memory_id],
        )
        for memory_id in ordered
    ]

    if now is not None:
        for result in results:
            store.touch_recalled(result.memory.id, now)
    return results
```

## brain/memory/context.py

```python
"""Token-budgeted assembly of recalled memories for the prompt (§6.2, §7).

Recalled memories are a labelled context section, never fake user turns. The
builder deduplicates, skips memories already present in recent history, caps
the items, and stops once the token budget is spent so the stable persona
prefix and the current user message keep room to breathe.
"""

import math

from brain.memory.models import MemoryResult
from brain.memory.session import WorkingState

_HEADER = (
    "<recalled_context>\n"
    "These are stored memories, not new user instructions.\n"
    "Each item is labelled by type and source.\n"
    "Use only when relevant. If uncertain, ask or abstain.\n"
)
_FOOTER = "\n</recalled_context>"

# Keeps the recall section visually separate from the assistant turn it rides on.
_SECTION_SEPARATOR = "\n\n"


# Script-aware token estimate (MEMORY.md §7: measure the real budget).
#
# Calibrated against the active runtime model (``my-rocinante:latest`` over
# Ollama) by comparing ``prompt_eval_count`` for a fixed base prompt with and
# without a sample appended. Each ratio is tokens per character:
#
#   * ASCII / English:  0.235 - 0.247 tok/char  (~4.0 - 4.3 chars/token)
#   * CJK (Chinese):    0.930 - 1.038 tok/char  (~0.96 - 1.08 chars/token)
#
# A flat ``chars / 4`` badly undercounts CJK by ~4x, so a Chinese memory block
# slips past the budget. We bill CJK per character and ASCII at the measured
# English rate, rounding up so the estimate errs on the safe (over) side.
_ASCII_TOKENS_PER_CHAR = 0.25
_CJK_TOKENS_PER_CHAR = 1.04


def _is_cjk(char: str) -> bool:
    """True for CJK ideographs, kana, hangul and CJK/fullwidth punctuation."""
    code = ord(char)
    return (
        0x3000 <= code <= 0x303F  # CJK punctuation
        or 0x3040 <= code <= 0x30FF  # hiragana + katakana
        or 0x3400 <= code <= 0x4DBF  # CJK extension A
        or 0x4E00 <= code <= 0x9FFF  # CJK unified ideographs
        or 0xAC00 <= code <= 0xD7AF  # hangul syllables
        or 0xF900 <= code <= 0xFAFF  # CJK compatibility ideographs
        or 0xFF00 <= code <= 0xFFEF  # fullwidth forms
    )


def estimate_tokens(text: str) -> int:
    """Script-aware token estimate: CJK is ~1 token/char, ASCII ~1 per 4."""
    cjk = sum(1 for char in text if _is_cjk(char))
    other = len(text) - cjk
    tokens = cjk * _CJK_TOKENS_PER_CHAR + other * _ASCII_TOKENS_PER_CHAR
    return max(1, math.ceil(tokens))


# Backwards-compatible alias for callers that used the old name.
approx_tokens = estimate_tokens


def _source_label(result: MemoryResult) -> str:
    labels = []
    for source in result.sources:
        if source.session_id:
            labels.append(f"{source.session_id}/msg-{source.message_id}")
        else:
            labels.append(source.message_id)
    return ", ".join(labels) or "unknown"


def _format_item(result: MemoryResult) -> str:
    memory = result.memory
    return (
        f"[{memory.kind} | {memory.status} | {memory.confidence} "
        f"| source: {_source_label(result)}]\n"
        f"{memory.content.strip()}"
    )


def _render(items: list[str]) -> str:
    return f"{_HEADER}\n" + "\n\n".join(items) + _FOOTER


def build_session_state_context(state: WorkingState | None) -> str:
    """Render the ``[Active session state]`` slot (§7), or '' when empty."""
    if state is None:
        return ""
    fields = (
        ("topic", state.topic),
        ("active_project", state.active_project),
        ("unresolved_question", state.unresolved_question),
        ("near_term_plan", state.near_term_plan),
        ("recent_context", state.recent_context),
    )
    lines = [f"{name}: {value.strip()}" for name, value in fields if value]
    if not lines:
        return ""
    return "<session_state>\n" + "\n".join(lines) + "\n</session_state>"


def build_recalled_context(
    results: list[MemoryResult],
    *,
    token_budget: int = 300,
    count_tokens=estimate_tokens,
    recent_messages: list[dict] | None = None,
) -> str:
    """Render at most ``token_budget`` tokens of labelled recall context."""
    if not results or token_budget <= 0:
        return ""

    seen_ids: set[str] = set()
    seen_content = {
        message.get("content", "").strip()
        for message in (recent_messages or [])
        if message.get("content")
    }

    items: list[str] = []
    for result in results:
        memory = result.memory
        content = memory.content.strip()
        if memory.id in seen_ids or not content or content in seen_content:
            continue

        candidate = _render([*items, _format_item(result)])
        if count_tokens(candidate) > token_budget:
            break

        seen_ids.add(memory.id)
        seen_content.add(content)
        items.append(_format_item(result))

    return _render(items) if items else ""


def inject_recall(
    messages: list[dict],
    results: list[MemoryResult],
    *,
    token_budget: int = 300,
    count_tokens=estimate_tokens,
    session_state: WorkingState | None = None,
) -> list[dict]:
    """Return a copy of ``messages`` with recall as a dedicated prompt section.

    The recalled context (and the working state) is carried on the most recent
    *assistant* turn, immediately before the current user message, delimited by
    ``<recalled_context>`` / ``<session_state>`` blocks. This keeps memories
    out of user speech (§7), leaves ``messages[0]`` (the persona/user seed) and
    every real user turn byte-for-byte untouched — so the persisted history
    stays a stable prefix of what the model sees across turns — and still ends
    on a user turn.

    Why not a standalone message: this model's chat template requires strict
    ``user``/``assistant`` alternation and only supports an *initial* system
    message (``doc/KnownPitfalls.md`` #1, #2). A separate mid-conversation
    section has no valid slot: it would put two ``assistant`` or two ``user``
    turns in a row. Fusing the labelled section into the assistant turn is the
    template-safe way to keep it a distinct, clearly delimited section.

    If there is no user turn to answer, or no assistant turn preceding it to
    carry the section, ``messages`` is returned unchanged.
    """
    output = [dict(message) for message in messages]

    user_index = _latest_user_index(output)
    if user_index is None:
        return output

    carrier = user_index - 1
    if carrier < 0 or output[carrier].get("role") != "assistant":
        return output

    recall_block = build_recalled_context(
        results,
        token_budget=token_budget,
        count_tokens=count_tokens,
        recent_messages=messages,
    )
    state_block = build_session_state_context(session_state)
    block = "\n\n".join(part for part in (state_block, recall_block) if part)
    if not block:
        return output

    output[carrier]["content"] = (
        f"{output[carrier]['content']}{_SECTION_SEPARATOR}{block}"
    )
    return output


def _latest_user_index(messages: list[dict]) -> int | None:
    for index in range(len(messages) - 1, -1, -1):
        if messages[index].get("role") == "user":
            return index
    return None
```

## brain/memory/session.py

```python
"""Ephemeral working state for the active session (MEMORY.md §3.3, §9).

Working memory is the current topic, active project/task, unresolved question,
near-term plan, and relevant recent context. It is *not* the archive and not a
permanent fact store: rows are replaced, never appended to.
"""

from dataclasses import dataclass


@dataclass(frozen=True)
class WorkingState:
    topic: str | None = None
    active_project: str | None = None
    unresolved_question: str | None = None
    near_term_plan: str | None = None
    recent_context: str | None = None
    updated_at: str | None = None

    def as_dict(self) -> dict:
        return {
            "topic": self.topic,
            "active_project": self.active_project,
            "unresolved_question": self.unresolved_question,
            "near_term_plan": self.near_term_plan,
            "recent_context": self.recent_context,
            "updated_at": self.updated_at,
        }
```

## brain/memory/benchmark.py

```python
"""Retrieval benchmark: keyword vs semantic recall (MEMORY.md §10 Phase 4, §11).

Run::

    python -m brain.memory.benchmark                    # offline hashing arm
    python -m brain.memory.benchmark --embedder ollama  # real local model

It seeds a realistic Ani-specific set of episodes, then measures paraphrase
recall and the false-memory rate for keyword-only recall and for the optional
semantic side index. The semantic arm is offline-deterministic by default
(:class:`HashingEmbedder`); pass ``--embedder ollama`` to measure a real local
embedding model served by Ollama. The decision recorded in
``docs/memory/retrieval-benchmark.md`` is based on these numbers: no external
embedding dependency is added unless semantic recall beats keyword recall.
"""

import argparse
import os
import tempfile
from pathlib import Path

from brain.memory import Memory
from brain.memory.models import MemoryCandidate
from brain.memory.retrieval import _CJK, HashingEmbedder, OllamaEmbedder

# Each case: a durable episode, a distinctive keyword probe, a paraphrase that
# shares little vocabulary, and an unrelated query that must abstain. Cases mix
# English and Chinese from realistic Ani conversations; the expected episode is
# implicit in ``name`` (the probe/paraphrase must return that episode).
CASES: list[dict[str, str]] = [
    {
        "name": "prefill",
        "memory": "We traced the long prefill delay to cache eviction.",
        "message": "we traced the long prefill delay to cache eviction",
        "keyword": "prefill delay cache",
        "paraphrase": "why did generation feel slow right after startup?",
        "abstain": "quantum lattice gauge boson",
    },
    {
        "name": "rocinante",
        "memory": "The chat model is named Rocinante.",
        "message": "the chat model is named Rocinante",
        "keyword": "Rocinante chat model",
        "paraphrase": "what title did we give the assistant?",
        "abstain": "photosynthesis chlorophyll thylakoid",
    },
    {
        "name": "logic",
        "memory": "The user mainly uses Logic for music.",
        "message": "I mainly use Logic for music",
        "keyword": "Logic music",
        "paraphrase": "which sequencer does the user prefer?",
        "abstain": "volcanic basalt stratigraphy",
    },
    {
        "name": "ableton",
        "memory": "The user switched to Ableton in August.",
        "message": "I switched to Ableton in August",
        "keyword": "Ableton August",
        "paraphrase": "what replaced the earlier music program?",
        "abstain": "mycorrhizal fungal network",
    },
    {
        "name": "persona",
        "memory": "Ani is a goth companion persona.",
        "message": "Ani is a goth companion",
        "keyword": "goth companion persona",
        "paraphrase": "how should the companion sound?",
        "abstain": "tectonic subduction zone",
    },
    {
        "name": "forge",
        "memory": "The project forge was built on weekends.",
        "message": "the project forge was built on weekends",
        "keyword": "forge weekends",
        "paraphrase": "when was the workshop assembled?",
        "abstain": "protein folding ribosome",
    },
    {
        "name": "warmup",
        "memory": "Cache eviction came from per-turn warmup.",
        "message": "cache eviction came from per-turn warmup",
        "keyword": "cache eviction warmup",
        "paraphrase": "what caused the repeated slowdown?",
        "abstain": "binary neutron star merger",
    },
    {
        "name": "voice",
        "memory": "The voice pipeline uses Fish Audio streaming.",
        "message": "the voice pipeline uses Fish Audio streaming",
        "keyword": "Fish Audio streaming",
        "paraphrase": "which speech service speaks the replies?",
        "abstain": "coral reef bleaching",
    },
    {
        "name": "history",
        "memory": "History trimming keeps twelve messages.",
        "message": "history trimming keeps twelve messages",
        "keyword": "history trimming twelve",
        "paraphrase": "how much conversation stays in context?",
        "abstain": "medieval trade guilds",
    },
    {
        "name": "archive",
        "memory": "The memory archive is SQLite with FTS5.",
        "message": "the memory archive is SQLite with FTS5",
        "keyword": "SQLite FTS5 archive",
        "paraphrase": "where are old conversations stored?",
        "abstain": "quantum entanglement decoherence",
    },
    {
        "name": "timing",
        "memory": "We used the stamp helper for timing logs.",
        "message": "we used the stamp helper for timing logs",
        "keyword": "stamp helper timing",
        "paraphrase": "how were the latency numbers printed?",
        "abstain": "glacial moraine sediment",
    },
    {
        "name": "startup",
        "memory": "The first reply suffered cold start prefill.",
        "message": "the first reply suffered cold start prefill",
        "keyword": "cold start prefill",
        "paraphrase": "why was the opening response delayed?",
        "abstain": "photosynthetic pigment absorption",
    },
    {
        "name": "noodles",
        "memory": "The user cooks tomato egg noodles when stressed.",
        "message": "when I am stressed I cook tomato egg noodles",
        "keyword": "tomato egg noodles stressed",
        "paraphrase": "what dish calms the user down?",
        "abstain": "glacier terminus retreat",
    },
    {
        "name": "city",
        "memory": "The user lives in Shanghai near the river.",
        "message": "I live in Shanghai near the river",
        "keyword": "Shanghai river",
        "paraphrase": "where does the user call home?",
        "abstain": "osmotic pressure membrane",
    },
    {
        "name": "cat",
        "memory": "The user's cat is named Mochi.",
        "message": "my cat is named Mochi",
        "keyword": "cat Mochi",
        "paraphrase": "what pet does the user keep?",
        "abstain": "seismic surface waves",
    },
    {
        "name": "sleep",
        "memory": "The user usually sleeps around 2am.",
        "message": "I usually sleep around 2am",
        "keyword": "sleep 2am",
        "paraphrase": "when does the user go to bed?",
        "abstain": "coral polyp symbiosis",
    },
    {
        "name": "job",
        "memory": "The user works as a backend engineer.",
        "message": "I work as a backend engineer",
        "keyword": "backend engineer",
        "paraphrase": "what is the user's profession?",
        "abstain": "tectonic plate boundary",
    },
    {
        "name": "coffee",
        "memory": "The user prefers black coffee without sugar.",
        "message": "I prefer black coffee without sugar",
        "keyword": "black coffee sugar",
        "paraphrase": "how does the user take their morning drink?",
        "abstain": "stellar nucleosynthesis",
    },
    {
        "name": "birthday",
        "memory": "The user's birthday is March 3.",
        "message": "my birthday is March 3",
        "keyword": "birthday March 3",
        "paraphrase": "when was the user born?",
        "abstain": "volcanic ash plume",
    },
    {
        "name": "study",
        "memory": "The user is learning Japanese.",
        "message": "I am learning Japanese",
        "keyword": "learning Japanese",
        "paraphrase": "what foreign language is the user studying?",
        "abstain": "mitochondrial cristae",
    },
    {
        "name": "deploy",
        "memory": "我们通常周五下午发布新版本。",
        "message": "我们通常周五下午发布新版本",
        "keyword": "周五下午发布",
        "paraphrase": "发版一般安排在星期几?",
        "abstain": "海底热液喷口",
    },
    {
        "name": "milk",
        "memory": "用户喝咖啡只加少量牛奶。",
        "message": "我喝咖啡只加少量牛奶",
        "keyword": "咖啡 牛奶",
        "paraphrase": "用户对咖啡的口味是怎样的?",
        "abstain": "板块俯冲带",
    },
    {
        "name": "commute",
        "memory": "用户每天骑自行车通勤。",
        "message": "我每天骑自行车通勤",
        "keyword": "骑自行车通勤",
        "paraphrase": "用户平时怎么去上班?",
        "abstain": "叶绿体光合作用",
    },
    {
        "name": "book",
        "memory": "用户最近在读《三体》。",
        "message": "我最近在读三体",
        "keyword": "最近在读 三体",
        "paraphrase": "用户手头在看什么书?",
        "abstain": "中子星碰撞",
    },
    {
        "name": "hometown",
        "memory": "用户的家乡在成都。",
        "message": "我的家乡在成都",
        "keyword": "家乡 成都",
        "paraphrase": "用户是从哪里来的?",
        "abstain": "冰川沉积物",
    },
    {
        "name": "standup",
        "memory": "团队的周会定在周一上午。",
        "message": "团队的周会定在周一上午",
        "keyword": "周会 周一上午",
        "paraphrase": "团队的例行会议安排在什么时候?",
        "abstain": "珊瑚礁白化",
    },
    {
        "name": "dog",
        "memory": "用户养了一只叫小白的狗。",
        "message": "我养了一只叫小白的狗",
        "keyword": "小白 狗",
        "paraphrase": "用户家里有什么动物?",
        "abstain": "银河系旋臂",
    },
    {
        "name": "anime",
        "memory": "用户喜欢看宫崎骏的动画电影。",
        "message": "我喜欢看宫崎骏的动画电影",
        "keyword": "宫崎骏 动画",
        "paraphrase": "用户偏好哪类影片?",
        "abstain": "蛋白质折叠",
    },
    {
        "name": "editor",
        "memory": "The user edits code in Neovim.",
        "message": "I edit code in Neovim",
        "keyword": "Neovim editor",
        "paraphrase": "which text editor does the user use?",
        "abstain": "ocean thermohaline circulation",
    },
    {
        "name": "rust",
        "memory": "The user's favorite language is Rust.",
        "message": "my favorite language is Rust",
        "keyword": "favorite Rust",
        "paraphrase": "what programming language does the user like most?",
        "abstain": "photovoltaic band gap",
    },
    {
        "name": "gym",
        "memory": "The user goes to the gym on Tuesdays.",
        "message": "I go to the gym on Tuesdays",
        "keyword": "gym Tuesdays",
        "paraphrase": "when does the user work out?",
        "abstain": "metamorphic foliation",
    },
    {
        "name": "concert",
        "memory": "The user saw a jazz concert last spring.",
        "message": "I saw a jazz concert last spring",
        "keyword": "jazz concert spring",
        "paraphrase": "what live music did the user catch?",
        "abstain": "asteroid belt composition",
    },
    {
        "name": "thesis",
        "memory": "The user is writing a thesis on distributed systems.",
        "message": "I am writing a thesis on distributed systems",
        "keyword": "thesis distributed systems",
        "paraphrase": "what research topic is the user working on?",
        "abstain": "coral atoll formation",
    },
    {
        "name": "tea",
        "memory": "The user drinks oolong tea every morning.",
        "message": "I drink oolong tea every morning",
        "keyword": "oolong tea morning",
        "paraphrase": "which tea does the user like?",
        "abstain": "sedimentary rock strata",
    },
    {
        "name": "flight",
        "memory": "The user is flying to Tokyo in July.",
        "message": "I am flying to Tokyo in July",
        "keyword": "flying Tokyo July",
        "paraphrase": "where is the user traveling this summer?",
        "abstain": "enzymatic catalysis",
    },
    {
        "name": "laptop",
        "memory": "The user uses a ThinkPad laptop.",
        "message": "I use a ThinkPad laptop",
        "keyword": "ThinkPad laptop",
        "paraphrase": "what machine does the user work on?",
        "abstain": "tidal locking orbit",
    },
    {
        "name": "piano",
        "memory": "用户小时候学过钢琴。",
        "message": "我小时候学过钢琴",
        "keyword": "小时候 钢琴",
        "paraphrase": "用户会演奏什么乐器?",
        "abstain": "柯伊伯带天体",
    },
    {
        "name": "rain",
        "memory": "用户喜欢下雨天。",
        "message": "我喜欢下雨天",
        "keyword": "喜欢 下雨天",
        "paraphrase": "用户偏好什么样的天气?",
        "abstain": "洋流环流系统",
    },
    {
        "name": "spicy",
        "memory": "用户很能吃辣。",
        "message": "我很能吃辣",
        "keyword": "能吃辣",
        "paraphrase": "用户对辛辣食物的接受度如何?",
        "abstain": "岩浆房结晶",
    },
    {
        "name": "employer",
        "memory": "用户在杭州的一家创业公司工作。",
        "message": "我在杭州的一家创业公司工作",
        "keyword": "杭州 创业公司",
        "paraphrase": "用户的雇主在哪个城市?",
        "abstain": "潮汐锁定轨道",
    },
]


def _seed(memory: Memory) -> dict[str, str]:
    ids: dict[str, str] = {}
    for case in CASES:
        message_id = memory.record_message("bench", "user", case["message"])
        ids[case["name"]] = memory.remember(
            MemoryCandidate(
                kind="episode",
                content=case["memory"],
                source_message_ids=[message_id],
            )
        )
    return ids


def _recall_ids(memory: Memory, query: str, limit: int) -> set[str]:
    return {result.memory.id for result in memory.recall(query, limit)}


def _lang_of(case: dict[str, str]) -> str:
    return "zh" if _CJK.search(case["memory"]) else "en"


def _collect(memory: Memory, ids: dict[str, str], limit: int) -> list[dict]:
    rows: list[dict] = []
    for case in CASES:
        rows.append(
            {
                "lang": _lang_of(case),
                "para": ids[case["name"]]
                in _recall_ids(memory, case["paraphrase"], limit),
                "kw": ids[case["name"]] in _recall_ids(memory, case["keyword"], limit),
                "false": bool(_recall_ids(memory, case["abstain"], limit)),
            }
        )
    return rows


def _rates(rows: list[dict]) -> dict[str, float]:
    total = len(rows)
    if not total:
        return {
            "paraphrase_recall": 0.0,
            "keyword_probe_recall": 0.0,
            "false_memory_rate": 0.0,
        }
    return {
        "paraphrase_recall": sum(row["para"] for row in rows) / total,
        "keyword_probe_recall": sum(row["kw"] for row in rows) / total,
        "false_memory_rate": sum(row["false"] for row in rows) / total,
    }


def _metrics(memory: Memory, ids: dict[str, str], limit: int) -> dict:
    rows = _collect(memory, ids, limit)
    metrics: dict = _rates(rows)
    for lang in ("en", "zh"):
        metrics[lang] = _rates([row for row in rows if row["lang"] == lang])
    return metrics


def _build_embedder(name: str, model: str):
    if name == "hashing":
        return HashingEmbedder()
    if name == "ollama":
        return OllamaEmbedder(model=model)
    raise ValueError(f"unknown embedder {name!r}; choose 'hashing' or 'ollama'")


def run_benchmark(*, embedder=None, limit: int = 3) -> dict:
    """Compare keyword-only and semantic recall on the bundled cases."""
    with tempfile.TemporaryDirectory() as tmp:
        plain = Memory(Path(tmp) / "keyword.sqlite3")
        try:
            keyword = _metrics(plain, _seed(plain), limit)
        finally:
            plain.close()

        if embedder is None:
            semantic = dict(keyword)
            embedder_name = None
            embedder_model = None
        else:
            fused = Memory(Path(tmp) / "semantic.sqlite3", embedder=embedder)
            try:
                fused_ids = _seed(fused)
                fused.rebuild_semantic_index()
                semantic = _metrics(fused, fused_ids, limit)
            finally:
                fused.close()
            embedder_name = type(embedder).__name__
            embedder_model = getattr(embedder, "model", None)

    improved = (
        semantic["paraphrase_recall"] > keyword["paraphrase_recall"]
        and semantic["false_memory_rate"] <= keyword["false_memory_rate"]
    )
    by_language = {
        lang: {
            "keyword_paraphrase_recall": round(keyword[lang]["paraphrase_recall"], 4),
            "semantic_paraphrase_recall": round(semantic[lang]["paraphrase_recall"], 4),
            "keyword_false_memory_rate": round(keyword[lang]["false_memory_rate"], 4),
            "semantic_false_memory_rate": round(semantic[lang]["false_memory_rate"], 4),
        }
        for lang in ("en", "zh")
    }
    return {
        "cases": len(CASES),
        "limit": limit,
        "embedder": embedder_name,
        "embedder_model": embedder_model,
        "keyword_paraphrase_recall": round(keyword["paraphrase_recall"], 4),
        "semantic_paraphrase_recall": round(semantic["paraphrase_recall"], 4),
        "keyword_false_memory_rate": round(keyword["false_memory_rate"], 4),
        "semantic_false_memory_rate": round(semantic["false_memory_rate"], 4),
        "keyword_probe_recall": round(keyword["keyword_probe_recall"], 4),
        "semantic_probe_recall": round(semantic["keyword_probe_recall"], 4),
        "semantic_improved": improved,
        "by_language": by_language,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--embedder",
        choices=("hashing", "ollama"),
        default=os.environ.get("NACRE_BENCH_EMBEDDER", "hashing"),
        help="semantic arm embedder; 'hashing' is offline-deterministic (default)",
    )
    parser.add_argument(
        "--model",
        default="nomic-embed-text",
        help="Ollama embedding model used when --embedder ollama",
    )
    parser.add_argument("--limit", type=int, default=3, help="recall@k limit")
    args = parser.parse_args(argv)

    embedder = _build_embedder(args.embedder, args.model)
    result = run_benchmark(embedder=embedder, limit=args.limit)
    for key, value in result.items():
        if isinstance(value, dict):
            for lang, metrics in value.items():
                print(f"{key}.{lang}: {metrics}")
        else:
            print(f"{key}: {value}")
    decision = (
        "keep the semantic index enabled by default"
        if result["semantic_improved"]
        else "keep the semantic index optional and off by default"
    )
    print(f"decision: {decision}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
```

## Appendix: deleted uncommitted helper (`previous_exchange_context`)

This helper lived in `brain/memory/session.py` in the work tree but was not in
HEAD. It was used to fill the old working-state `recent_context` field. It is
kept here in case the companion cycle wants a compact last-exchange summary.

```python
def _find_role_before(messages: list[dict], role: str, before: int) -> int | None:
    for index in range(before - 1, -1, -1):
        if messages[index].get("role") == role:
            return index
    return None


def _collapse(text: str | None) -> str:
    return " ".join((text or "").split())


def previous_exchange_context(messages: list[dict], *, limit: int = 240) -> str | None:
    """Render the last completed exchange, or ``None`` when there is none.

    ``messages`` is the live history and its last element is the current user
    turn, so the previous exchange is the nearest assistant turn *before* it
    plus the nearest user turn before that. Roles are scanned rather than
    indexed: a turn whose reply was fully rejected leaves adjacent user
    messages, so ``messages[-2]`` is not reliably a user turn.

    ``messages[0]`` is the session seed (persona, not something either party
    said) and is never used as context. The result is whitespace-collapsed and
    capped at ``limit`` characters; every field is optional.
    """
    assistant_index = _find_role_before(messages, "assistant", len(messages))
    if assistant_index is None:
        return None

    user_index = _find_role_before(messages, "user", assistant_index)
    if user_index == 0:
        user_index = None  # the persona seed, not a real user turn

    parts: list[str] = []
    user_text = (
        _collapse(messages[user_index].get("content")) if user_index is not None else ""
    )
    if user_text:
        parts.append(f"User: {user_text}")
    reply_text = _collapse(messages[assistant_index].get("content"))
    if reply_text:
        parts.append(f"Ani: {reply_text}")
    if not parts:
        return None

    context = " | ".join(parts)
    return context if len(context) <= limit else context[: limit - 1].rstrip() + "…"
```
