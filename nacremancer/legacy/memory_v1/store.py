"""SQLite storage for memory entries.

One table plus an FTS5 index. That is the whole store: no message archive, no
embedding side index, no working-state table. Those were premature for the
current design (see MEMORY.md); the companion cycle decides *what* to write,
this module only persists it and finds it again.
"""

import sqlite3
from pathlib import Path

from brain..models import MemoryEntry

# Bump when a migration is added; each entry upgrades v(n) -> v(n+1).
# Versions 1-6 belonged to the earlier, heavier design. Keeping the version
# number means existing databases upgrade in place instead of being rebuilt.
SCHEMA_VERSION = 17

_MIGRATIONS: dict[int, list[str]] = {
    7: [
        """
        CREATE TABLE IF NOT EXISTS memory_entries (
            id          TEXT PRIMARY KEY,
            content     TEXT NOT NULL,
            topic       TEXT,
            keywords    TEXT NOT NULL DEFAULT '',
            with_whom   TEXT,
            happened_at TEXT NOT NULL,
            recorded_at TEXT NOT NULL
        )
        """,
        "CREATE INDEX IF NOT EXISTS idx_memory_entries_person "
        "ON memory_entries(with_whom, happened_at)",
        "CREATE INDEX IF NOT EXISTS idx_memory_entries_time "
        "ON memory_entries(happened_at)",
        # A distinct FTS name avoids colliding with the old ``memory_fts``
        # table still present in databases created by the previous design.
        """
        CREATE VIRTUAL TABLE IF NOT EXISTS memory_entry_fts USING fts5(
            content, topic, keywords,
            content='memory_entries',
            content_rowid='rowid'
        )
        """,
        """
        CREATE TRIGGER IF NOT EXISTS memory_entries_ai
        AFTER INSERT ON memory_entries BEGIN
            INSERT INTO memory_entry_fts(rowid, content, topic, keywords)
            VALUES (new.rowid, new.content, new.topic, new.keywords);
        END
        """,
        """
        CREATE TRIGGER IF NOT EXISTS memory_entries_ad
        AFTER DELETE ON memory_entries BEGIN
            INSERT INTO memory_entry_fts(memory_entry_fts, rowid, content, topic, keywords)
            VALUES ('delete', old.rowid, old.content, old.topic, old.keywords);
        END
        """,
        """
        CREATE TRIGGER IF NOT EXISTS memory_entries_au
        AFTER UPDATE OF content, topic, keywords ON memory_entries BEGIN
            INSERT INTO memory_entry_fts(memory_entry_fts, rowid, content, topic, keywords)
            VALUES ('delete', old.rowid, old.content, old.topic, old.keywords);
            INSERT INTO memory_entry_fts(rowid, content, topic, keywords)
            VALUES (new.rowid, new.content, new.topic, new.keywords);
        END
        """,
        "INSERT INTO memory_entry_fts(memory_entry_fts) VALUES ('rebuild')",
    ],
    8: [
        # Dreaming reads experience events and writes structured long-term
        # Knowledge with provenance. The existing table stays the one long-term
        # memory store; these columns carry the fields dreaming needs.
        "ALTER TABLE memory_entries ADD COLUMN type TEXT NOT NULL DEFAULT 'note'",
        "ALTER TABLE memory_entries ADD COLUMN lifecycle_state TEXT NOT NULL DEFAULT 'active'",
        "ALTER TABLE memory_entries ADD COLUMN importance REAL NOT NULL DEFAULT 0.5",
        "ALTER TABLE memory_entries ADD COLUMN confidence REAL NOT NULL DEFAULT 1.0",
        "ALTER TABLE memory_entries ADD COLUMN version INTEGER NOT NULL DEFAULT 1",
        "ALTER TABLE memory_entries ADD COLUMN updated_at TEXT",
        "UPDATE memory_entries SET updated_at = recorded_at WHERE updated_at IS NULL",
        """
        CREATE TABLE IF NOT EXISTS experience_events (
            seq               INTEGER PRIMARY KEY AUTOINCREMENT,
            id                TEXT NOT NULL UNIQUE,
            timestamp         TEXT NOT NULL,
            content           TEXT NOT NULL,
            importance        REAL NOT NULL,
            source_id         TEXT NOT NULL,
            processing_status TEXT NOT NULL DEFAULT 'pending',
            topic             TEXT,
            keywords          TEXT NOT NULL DEFAULT '',
            with_whom         TEXT
        )
        """,
        "CREATE INDEX IF NOT EXISTS idx_experience_events_pending "
        "ON experience_events(processing_status, seq)",
        """
        CREATE TABLE IF NOT EXISTS evidence (
            id              TEXT PRIMARY KEY,
            memory_id       TEXT NOT NULL,
            source_event_id TEXT NOT NULL,
            evidence_type   TEXT NOT NULL,
            excerpt         TEXT NOT NULL,
            timestamp       TEXT NOT NULL
        )
        """,
        "CREATE INDEX IF NOT EXISTS idx_evidence_memory ON evidence(memory_id)",
        "CREATE INDEX IF NOT EXISTS idx_evidence_event ON evidence(source_event_id)",
        """
        CREATE TABLE IF NOT EXISTS memory_versions (
            id               TEXT PRIMARY KEY,
            memory_id        TEXT NOT NULL,
            version          INTEGER NOT NULL,
            previous_content TEXT,
            new_content      TEXT NOT NULL,
            change_reason    TEXT,
            evidence_ids     TEXT NOT NULL DEFAULT '[]',
            dreaming_run_id  TEXT,
            created_at       TEXT NOT NULL
        )
        """,
        "CREATE INDEX IF NOT EXISTS idx_memory_versions_memory "
        "ON memory_versions(memory_id)",
        "CREATE INDEX IF NOT EXISTS idx_memory_versions_run "
        "ON memory_versions(dreaming_run_id)",
        """
        CREATE TABLE IF NOT EXISTS dreaming_runs (
            id               TEXT PRIMARY KEY,
            started_at       TEXT NOT NULL,
            completed_at     TEXT,
            status           TEXT NOT NULL,
            input_checkpoint INTEGER NOT NULL DEFAULT 0,
            output_checkpoint INTEGER,
            model_config     TEXT,
            resource_usage   TEXT,
            snapshot         TEXT,
            error            TEXT
        )
        """,
        "CREATE INDEX IF NOT EXISTS idx_dreaming_runs_status "
        "ON dreaming_runs(status, completed_at)",
        """
        CREATE TABLE IF NOT EXISTS dream_requests (
            id                TEXT PRIMARY KEY,
            created_at        TEXT NOT NULL,
            status            TEXT NOT NULL DEFAULT 'pending',
            reason            TEXT NOT NULL,
            event_count       INTEGER NOT NULL,
            total_value       REAL NOT NULL,
            trigger_checkpoint INTEGER NOT NULL
        )
        """,
    ],
    9: [
        "CREATE UNIQUE INDEX IF NOT EXISTS idx_dream_requests_one_pending "
        "ON dream_requests(status, trigger_checkpoint) WHERE status = 'pending'",
    ],
    10: [
        # Exploration produces proposals that are deliberately kept apart from
        # Knowledge/memory_entries. They are traceable to snapshot ids and can
        # be reviewed or verified later without ever becoming facts by default.
        """
        CREATE TABLE IF NOT EXISTS associations (
            id                 TEXT PRIMARY KEY,
            dreaming_run_id    TEXT NOT NULL,
            source_memory_id   TEXT NOT NULL,
            target_memory_id   TEXT NOT NULL,
            description        TEXT NOT NULL,
            confidence         REAL NOT NULL,
            memory_ids         TEXT NOT NULL DEFAULT '[]',
            evidence_event_ids TEXT NOT NULL DEFAULT '[]',
            topic              TEXT,
            status             TEXT NOT NULL DEFAULT 'proposed',
            created_at         TEXT NOT NULL
        )
        """,
        "CREATE INDEX IF NOT EXISTS idx_associations_run "
        "ON associations(dreaming_run_id)",
        """
        CREATE TABLE IF NOT EXISTS hypotheses (
            id                         TEXT PRIMARY KEY,
            dreaming_run_id            TEXT NOT NULL,
            statement                  TEXT NOT NULL,
            confidence                 REAL NOT NULL,
            supporting_evidence_ids    TEXT NOT NULL DEFAULT '[]',
            contradicting_evidence_ids TEXT NOT NULL DEFAULT '[]',
            related_memory_ids         TEXT NOT NULL DEFAULT '[]',
            topic                      TEXT,
            status                     TEXT NOT NULL DEFAULT 'proposed',
            created_at                 TEXT NOT NULL,
            last_reviewed_at           TEXT
        )
        """,
        "CREATE INDEX IF NOT EXISTS idx_hypotheses_run ON hypotheses(dreaming_run_id)",
        """
        CREATE TABLE IF NOT EXISTS open_questions (
            id                   TEXT PRIMARY KEY,
            dreaming_run_id      TEXT NOT NULL,
            question             TEXT NOT NULL,
            related_memory_ids   TEXT NOT NULL DEFAULT '[]',
            related_evidence_ids TEXT NOT NULL DEFAULT '[]',
            current_hypothesis   TEXT,
            topic                TEXT,
            status               TEXT NOT NULL DEFAULT 'open',
            created_at           TEXT NOT NULL
        )
        """,
        "CREATE INDEX IF NOT EXISTS idx_open_questions_run "
        "ON open_questions(dreaming_run_id)",
    ],
    11: [
        # Verification keeps an audit trail of each reflection round and budget
        # usage. Hypotheses retain their final status/confidence in their own
        # table; unresolved hypotheses are also mirrored as Open Questions.
        """
        CREATE TABLE IF NOT EXISTS verification_rounds (
            id                         TEXT PRIMARY KEY,
            dreaming_run_id            TEXT NOT NULL,
            hypothesis_id              TEXT NOT NULL,
            round_index                INTEGER NOT NULL,
            decision                   TEXT NOT NULL,
            statement                  TEXT NOT NULL,
            confidence                 REAL NOT NULL,
            supporting_evidence_ids    TEXT NOT NULL DEFAULT '[]',
            contradicting_evidence_ids TEXT NOT NULL DEFAULT '[]',
            related_memory_ids         TEXT NOT NULL DEFAULT '[]',
            retrieved_memory_ids       TEXT NOT NULL DEFAULT '[]',
            retrieved_event_ids        TEXT NOT NULL DEFAULT '[]',
            question                   TEXT,
            rationale                  TEXT,
            continue_reflection        INTEGER NOT NULL DEFAULT 0,
            evidence_profile           TEXT NOT NULL DEFAULT '{}',
            created_at                 TEXT NOT NULL
        )
        """,
        "CREATE INDEX IF NOT EXISTS idx_verification_rounds_run "
        "ON verification_rounds(dreaming_run_id)",
        "CREATE INDEX IF NOT EXISTS idx_verification_rounds_hypothesis "
        "ON verification_rounds(hypothesis_id, round_index)",
    ],
    12: [
        # #58: proposed changes to existing long-term memories. Pending rows
        # wait for explicit accept/reject; auto-committed and decided rows are
        # kept for audit without-ever merging Memory and Relationship data.
        """
        CREATE TABLE IF NOT EXISTS memory_change_proposals (
            id                 TEXT PRIMARY KEY,
            dreaming_run_id    TEXT NOT NULL,
            operation          TEXT NOT NULL,
            target_memory_ids  TEXT NOT NULL DEFAULT '[]',
            proposed_content   TEXT NOT NULL,
            previous_versions  TEXT NOT NULL DEFAULT '[]',
            change_reason      TEXT NOT NULL,
            evidence_ids       TEXT NOT NULL DEFAULT '[]',
            confidence         REAL NOT NULL,
            disputed           INTEGER NOT NULL DEFAULT 0,
            status             TEXT NOT NULL DEFAULT 'pending',
            created_at         TEXT NOT NULL,
            decided_at         TEXT
        )
        """,
        "CREATE INDEX IF NOT EXISTS idx_memory_change_proposals_run "
        "ON memory_change_proposals(dreaming_run_id)",
        "CREATE INDEX IF NOT EXISTS idx_memory_change_proposals_status "
        "ON memory_change_proposals(status, created_at)",
        # #61: neutral Relationship Update Proposals produced by Dreaming.
        # Stored beside the memory DB only as dreaming audit rows; delivery
        # goes through the independent Relationship Runtime contract.
        """
        CREATE TABLE IF NOT EXISTS relationship_proposals (
            id                        TEXT PRIMARY KEY,
            dreaming_run_id           TEXT NOT NULL,
            target_subject_id         TEXT NOT NULL,
            owner_id                  TEXT,
            observations              TEXT NOT NULL DEFAULT '[]',
            change_reasons            TEXT NOT NULL DEFAULT '[]',
            revisions                 TEXT NOT NULL DEFAULT '[]',
            dimension_updates         TEXT NOT NULL DEFAULT '{}',
            relationship_assessments  TEXT NOT NULL DEFAULT '[]',
            other_attitude_estimate   TEXT,
            evidence_ids              TEXT NOT NULL DEFAULT '[]',
            reason                    TEXT,
            source                    TEXT NOT NULL DEFAULT 'model_proposal',
            status                    TEXT NOT NULL DEFAULT 'pending',
            created_at                TEXT NOT NULL,
            decided_at                TEXT,
            decision_reason           TEXT
        )
        """,
        "CREATE INDEX IF NOT EXISTS idx_relationship_proposals_run "
        "ON relationship_proposals(dreaming_run_id)",
        "CREATE INDEX IF NOT EXISTS idx_relationship_proposals_status "
        "ON relationship_proposals(status, created_at)",
    ],
    13: [
        # #59: Core Memory protection, promotion proposals and rollback.
        "ALTER TABLE memory_entries ADD COLUMN core_kind TEXT",
        "ALTER TABLE memory_entries ADD COLUMN core_reason TEXT",
        "ALTER TABLE memory_entries ADD COLUMN core_marked_at TEXT",
        """
        CREATE TABLE IF NOT EXISTS core_memory_proposals (
            id                TEXT PRIMARY KEY,
            memory_id         TEXT NOT NULL,
            dreaming_run_id   TEXT,
            reason            TEXT NOT NULL,
            evidence_ids      TEXT NOT NULL DEFAULT '[]',
            status            TEXT NOT NULL DEFAULT 'pending',
            created_at        TEXT NOT NULL,
            decided_at        TEXT
        )
        """,
        "CREATE INDEX IF NOT EXISTS idx_core_memory_proposals_memory "
        "ON core_memory_proposals(memory_id)",
        "CREATE INDEX IF NOT EXISTS idx_core_memory_proposals_status "
        "ON core_memory_proposals(status, created_at)",
    ],
    14: [
        # #60: Forgetting lifecycle and the on-demand Evidence Archive.
        "ALTER TABLE memory_entries ADD COLUMN last_accessed_at TEXT",
        "ALTER TABLE memory_entries ADD COLUMN dormant_since TEXT",
        "ALTER TABLE memory_entries ADD COLUMN reactivation_count INTEGER NOT NULL DEFAULT 0",
        "ALTER TABLE evidence ADD COLUMN archived INTEGER NOT NULL DEFAULT 0",
        "ALTER TABLE evidence ADD COLUMN archived_at TEXT",
        "CREATE INDEX IF NOT EXISTS idx_evidence_archived "
        "ON evidence(archived, archived_at)",
    ],
    15: [
        # #62/#63: crash-recovery run stages, retry attempts, and open-question
        # reactivation traceability.
        "ALTER TABLE dreaming_runs ADD COLUMN stage TEXT",
        "ALTER TABLE dreaming_runs ADD COLUMN attempts INTEGER NOT NULL DEFAULT 0",
        "ALTER TABLE dreaming_runs ADD COLUMN stage_updated_at TEXT",
        "ALTER TABLE open_questions ADD COLUMN reactivated_by_run_id TEXT",
        "ALTER TABLE open_questions ADD COLUMN reactivated_at TEXT",
        "CREATE INDEX IF NOT EXISTS idx_open_questions_status "
        "ON open_questions(status, created_at)",
    ],
    16: [
        # Memory selection for Dreaming: track when each memory was last included
        # so old memories rotate back into context instead of starving.
        "ALTER TABLE memory_entries ADD COLUMN last_dreamed_at TEXT",
        "CREATE INDEX IF NOT EXISTS idx_memory_entries_dreamed "
        "ON memory_entries(last_dreamed_at)",
    ],
    17: [
        # Explicit subject attribution: who said, experienced, acted, or is
        # described. Kept separate from with_whom (relationship scope).
        "ALTER TABLE memory_entries ADD COLUMN subject TEXT",
        "ALTER TABLE experience_events ADD COLUMN speaker TEXT",
        "ALTER TABLE experience_events ADD COLUMN experiencer TEXT",
        "ALTER TABLE experience_events ADD COLUMN actor TEXT",
        "ALTER TABLE experience_events ADD COLUMN subject TEXT",
        "ALTER TABLE hypotheses ADD COLUMN subject TEXT",
        "ALTER TABLE verification_rounds ADD COLUMN subject TEXT",
    ],
}


def _to_entry(row: sqlite3.Row) -> MemoryEntry:
    values = dict(row)
    values["keywords"] = tuple(
        word for word in (values.get("keywords") or "").split() if word
    )
    return MemoryEntry(**values)


def open_connection(path: str | Path, *, read_only: bool = False) -> sqlite3.Connection:
    """Open a migrated connection to the memory database.

    Shared by :class:`Store` and the dreaming store so both see the same
    schema. Callers own the returned connection and must close it. A
    ``read_only`` connection never creates directories/files or migrates.
    """
    path = Path(path)
    if read_only:
        if not path.exists():
            raise FileNotFoundError(path)
        conn = sqlite3.connect(
            f"{path.resolve().as_uri()}?mode=ro",
            uri=True,
            check_same_thread=False,
        )
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA busy_timeout = 5000")
        return conn
    path.parent.mkdir(parents=True, exist_ok=True)
    # Recalled on the main thread each turn, written by the background notice
    # worker and dreaming. The serialized threading mode
    # (sqlite3.threadsafety == 3) serializes access to one connection, so
    # disabling the per-thread guard is safe; busy_timeout absorbs the brief
    # in-flight windows.
    conn = sqlite3.connect(path, check_same_thread=False)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA busy_timeout = 5000")
    _migrate(conn)
    return conn


def _migrate(conn: sqlite3.Connection) -> None:
    # Take the write lock before reading the version so concurrent openers
    # cannot both migrate from the same old version (v8 uses non-idempotent
    # ALTER TABLE statements). busy_timeout absorbs the wait.
    conn.execute("BEGIN IMMEDIATE")
    try:
        current = conn.execute("PRAGMA user_version").fetchone()[0]
        for version in range(current + 1, SCHEMA_VERSION + 1):
            for statement in _MIGRATIONS.get(version, []):
                conn.execute(statement)
            conn.execute(f"PRAGMA user_version = {version}")
    except BaseException:
        conn.rollback()
        raise
    else:
        conn.commit()


class Store:
    """Owns one ``sqlite3`` connection and brings it to the current schema."""

    def __init__(self, path: str | Path, *, read_only: bool = False) -> None:
        self.path = Path(path)
        self._conn = open_connection(self.path, read_only=read_only)
        # A read-only connection never migrates, so it can open a database
        # written by an older schema. Reads tolerate missing newer columns
        # instead of failing with "no such column".
        self._columns = {
            row["name"]
            for row in self._conn.execute("PRAGMA table_info(memory_entries)")
        }

    # -- writes ------------------------------------------------------------

    def _insert_entry(self, entry: MemoryEntry) -> None:
        self._conn.execute(
            "INSERT INTO memory_entries "
            "(id, content, topic, keywords, with_whom, subject, happened_at, "
            "recorded_at) "
            "VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
            (
                entry.id,
                entry.content,
                entry.topic,
                " ".join(entry.keywords),
                entry.with_whom,
                entry.subject,
                entry.happened_at,
                entry.recorded_at,
            ),
        )

    def insert_entry(self, entry: MemoryEntry) -> None:
        with self._conn:
            self._insert_entry(entry)

    def insert_entry_with_event(self, entry: MemoryEntry, event: dict) -> None:
        """Insert a memory entry and its experience event in one transaction."""
        with self._conn:
            self._insert_entry(entry)
            self._conn.execute(
                "UPDATE memory_entries SET importance = ?, confidence = 1.0 "
                "WHERE id = ?",
                (float(event["importance"]), entry.id),
            )
            self._conn.execute(
                "INSERT INTO experience_events "
                "(id, timestamp, content, importance, source_id, processing_status, "
                "topic, keywords, with_whom, speaker, experiencer, actor, subject) "
                "VALUES (?, ?, ?, ?, ?, 'pending', ?, ?, ?, ?, ?, ?, ?)",
                (
                    event["id"],
                    event["timestamp"],
                    event["content"],
                    event["importance"],
                    event["source_id"],
                    event["topic"],
                    event["keywords"],
                    event["with_whom"],
                    event.get("speaker"),
                    event.get("experiencer"),
                    event.get("actor"),
                    event.get("subject"),
                ),
            )

    # -- reads -------------------------------------------------------------

    def _entry_columns(self) -> str:
        parts = ["id", "content", "topic", "keywords", "with_whom"]
        parts.append("subject" if "subject" in self._columns else "NULL AS subject")
        parts.extend(["happened_at", "recorded_at"])
        return ", ".join(part if " AS " in part else f"m.{part}" for part in parts)

    def _filters(
        self, with_whom: str | None, topic: str | None
    ) -> tuple[str, tuple[str, ...]]:
        clauses: list[str] = []
        if "lifecycle_state" in self._columns:
            clauses.append(" AND m.lifecycle_state = 'active'")
        params: list[str] = []
        if with_whom is not None:
            clauses.append(" AND m.with_whom = ?")
            params.append(with_whom)
        if topic is not None:
            clauses.append(" AND m.topic = ?")
            params.append(topic)
        return "".join(clauses), tuple(params)

    def search_fts(
        self,
        match: str,
        limit: int,
        *,
        with_whom: str | None = None,
        topic: str | None = None,
    ) -> list[MemoryEntry]:
        """Full-text hits, best match first (bm25 order)."""
        filter_sql, filter_params = self._filters(with_whom, topic)
        rows = self._conn.execute(
            f"SELECT {self._entry_columns()} "
            "FROM memory_entry_fts JOIN memory_entries m "
            "ON m.rowid = memory_entry_fts.rowid "
            f"WHERE memory_entry_fts MATCH ?{filter_sql} "
            "ORDER BY bm25(memory_entry_fts) LIMIT ?",
            (match, *filter_params, limit),
        ).fetchall()
        return [_to_entry(row) for row in rows]

    def search_like(
        self,
        terms: list[str],
        limit: int,
        *,
        with_whom: str | None = None,
        topic: str | None = None,
    ) -> list[MemoryEntry]:
        """Substring fallback for scripts FTS5 does not tokenize (e.g. CJK)."""
        if not terms:
            return []
        columns = ("m.content", "m.topic", "m.keywords")
        clauses = " OR ".join(
            f"{column} LIKE ?" for term in terms for column in columns
        )
        params = [f"%{term}%" for term in terms for _ in columns]
        filter_sql, filter_params = self._filters(with_whom, topic)
        rows = self._conn.execute(
            f"SELECT {self._entry_columns()} "
            "FROM memory_entries m "
            f"WHERE ({clauses}){filter_sql} "
            "ORDER BY m.happened_at DESC, m.recorded_at DESC LIMIT ?",
            (*params, *filter_params, limit),
        ).fetchall()
        return [_to_entry(row) for row in rows]

    def recent_entries(
        self,
        limit: int,
        *,
        with_whom: str | None = None,
        topic: str | None = None,
    ) -> list[MemoryEntry]:
        """Most recent entries, optionally only one person and/or one topic."""
        filter_sql, filter_params = self._filters(with_whom, topic)
        rows = self._conn.execute(
            f"SELECT {self._entry_columns()} "
            "FROM memory_entries m "
            f"WHERE 1 = 1{filter_sql} "
            "ORDER BY m.happened_at DESC, m.recorded_at DESC LIMIT ?",
            (*filter_params, limit),
        ).fetchall()
        return [_to_entry(row) for row in rows]

    # -- maintenance -------------------------------------------------------

    def rebuild_index(self) -> None:
        with self._conn:
            self._conn.execute(
                "INSERT INTO memory_entry_fts(memory_entry_fts) VALUES ('rebuild')"
            )

    def close(self) -> None:
        self._conn.close()

    def __enter__(self) -> "Store":
        return self

    def __exit__(self, *exc) -> None:
        self.close()
