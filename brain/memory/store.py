"""SQLite storage for memory entries.

One table plus an FTS5 index. That is the whole store: no message archive, no
embedding side index, no working-state table. Those were premature for the
current design (see MEMORY.md); the companion cycle decides *what* to write,
this module only persists it and finds it again.
"""

import sqlite3
from pathlib import Path

from brain.memory.models import MemoryEntry

# Bump when a migration is added; each entry upgrades v(n) -> v(n+1).
# Versions 1-6 belonged to the earlier, heavier design. Keeping the version
# number means existing databases upgrade in place instead of being rebuilt.
SCHEMA_VERSION = 7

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
}

_ENTRY_COLUMNS = "id, content, topic, keywords, with_whom, happened_at, recorded_at"


def _to_entry(row: sqlite3.Row) -> MemoryEntry:
    values = dict(row)
    values["keywords"] = tuple(
        word for word in (values.get("keywords") or "").split() if word
    )
    return MemoryEntry(**values)


class Store:
    """Owns one ``sqlite3`` connection and brings it to the current schema."""

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        # Recalled on the main thread each turn, written by the background notice
        # worker. The serialized threading mode (sqlite3.threadsafety == 3)
        # serializes access to one connection, so disabling the per-thread guard
        # is safe; busy_timeout absorbs the brief in-flight windows.
        self._conn = sqlite3.connect(self.path, check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        self._conn.execute("PRAGMA busy_timeout = 5000")
        self._migrate()

    # -- schema ------------------------------------------------------------

    def _migrate(self) -> None:
        current = self._conn.execute("PRAGMA user_version").fetchone()[0]
        for version in range(current + 1, SCHEMA_VERSION + 1):
            with self._conn:
                for statement in _MIGRATIONS.get(version, []):
                    self._conn.execute(statement)
                self._conn.execute(f"PRAGMA user_version = {version}")

    # -- writes ------------------------------------------------------------

    def insert_entry(self, entry: MemoryEntry) -> None:
        with self._conn:
            self._conn.execute(
                "INSERT INTO memory_entries "
                "(id, content, topic, keywords, with_whom, happened_at, recorded_at) "
                "VALUES (?, ?, ?, ?, ?, ?, ?)",
                (
                    entry.id,
                    entry.content,
                    entry.topic,
                    " ".join(entry.keywords),
                    entry.with_whom,
                    entry.happened_at,
                    entry.recorded_at,
                ),
            )

    # -- reads -------------------------------------------------------------

    @staticmethod
    def _filters(
        with_whom: str | None, topic: str | None
    ) -> tuple[str, tuple[str, ...]]:
        clauses: list[str] = []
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
            f"SELECT m.{_ENTRY_COLUMNS.replace(', ', ', m.')} "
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
            f"SELECT m.{_ENTRY_COLUMNS.replace(', ', ', m.')} "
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
            f"SELECT m.{_ENTRY_COLUMNS.replace(', ', ', m.')} "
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
