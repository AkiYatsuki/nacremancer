"""Idempotent migration from string ``nodes.topic`` to the Topic registry.

The migration runs transactionally, after a SQLite backup of the database. It
creates ``topics`` rows for distinct legacy labels, extracts a leading emoji
into ``emoji``, keeps the remaining semantic text in ``name``, and rewrites
nodes to reference ``topic_id``. Only exact normalized duplicates merge; no
fuzzy or semantic consolidation is performed.
"""

from __future__ import annotations

import sqlite3
import uuid
from datetime import datetime, timezone
from pathlib import Path

from .topics import normalize_topic_name, split_topic_label

_TOPICS_TABLE = """
CREATE TABLE IF NOT EXISTS topics (
    id          TEXT PRIMARY KEY,
    name        TEXT NOT NULL,
    emoji       TEXT,
    normalized  TEXT NOT NULL UNIQUE
)
"""


def topic_backup_path(db: Path) -> Path:
    stamp = datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S")
    return db.with_name(f"{db.name}.topics-bak-{stamp}")


def backup_database(db: Path, target: Path) -> None:
    """Write a consistent snapshot using SQLite's backup API."""
    source = sqlite3.connect(f"file:{db}?mode=ro", uri=True)
    try:
        destination = sqlite3.connect(target)
        try:
            source.backup(destination)
        finally:
            destination.close()
    finally:
        source.close()


def needs_topic_migration(conn: sqlite3.Connection) -> bool:
    """True when ``nodes`` still carries the legacy ``topic`` text column."""
    exists = conn.execute(
        "SELECT 1 FROM sqlite_master WHERE type = 'table' AND name = 'nodes'"
    ).fetchone()
    if exists is None:
        return False
    columns = {row[1] for row in conn.execute("PRAGMA table_info(nodes)").fetchall()}
    return "topic" in columns


def migrate_legacy_topics(
    conn: sqlite3.Connection,
    db_path: Path | None = None,
    *,
    backup: bool = True,
) -> bool:
    """Apply the legacy string-topic -> registry migration transactionally.

    Returns ``True`` when a migration ran, ``False`` when already current.
    Raises on failure after rolling back all schema and data changes.
    """
    if not needs_topic_migration(conn):
        return False

    backup_target: Path | None = None
    if backup and db_path is not None and db_path.exists():
        backup_target = topic_backup_path(db_path)
        backup_database(db_path, backup_target)

    foreign_keys = conn.execute("PRAGMA foreign_keys").fetchone()[0]
    if foreign_keys:
        conn.execute("PRAGMA foreign_keys = OFF")
    try:
        conn.execute("BEGIN IMMEDIATE")
        conn.execute(_TOPICS_TABLE)
        columns = {
            row[1] for row in conn.execute("PRAGMA table_info(nodes)").fetchall()
        }
        if "topic_id" not in columns:
            conn.execute(
                "ALTER TABLE nodes ADD COLUMN topic_id TEXT "
                "REFERENCES topics(id) ON DELETE SET NULL"
            )

        existing: dict[str, str] = {
            str(row[0]): str(row[1])
            for row in conn.execute("SELECT normalized, id FROM topics").fetchall()
        }
        legacy_rows = conn.execute(
            """
            SELECT topic FROM nodes
            WHERE topic IS NOT NULL AND TRIM(topic) != ''
            GROUP BY topic
            ORDER BY MIN(COALESCE(happened_at, created_at)), topic
            """
        ).fetchall()
        mapping: dict[str, str] = {}
        for (legacy,) in legacy_rows:
            split = split_topic_label(legacy)
            if split is None:
                continue
            name, emoji = split
            normalized = normalize_topic_name(name)
            if not normalized:
                continue
            topic_id = existing.get(normalized)
            if topic_id is None:
                topic_id = uuid.uuid4().hex
                conn.execute(
                    "INSERT INTO topics (id, name, emoji, normalized) "
                    "VALUES (?, ?, ?, ?)",
                    (topic_id, name, emoji, normalized),
                )
                existing[normalized] = topic_id
            mapping[legacy] = topic_id

        for legacy, topic_id in mapping.items():
            conn.execute(
                "UPDATE nodes SET topic_id = ? WHERE topic = ?",
                (topic_id, legacy),
            )

        conn.execute("DROP INDEX IF EXISTS idx_nodes_topic")
        conn.execute("ALTER TABLE nodes DROP COLUMN topic")
        conn.execute(
            "CREATE INDEX IF NOT EXISTS idx_nodes_topic_id ON nodes(topic_id)"
        )
        conn.execute("COMMIT")
    except Exception:
        if conn.in_transaction:
            conn.execute("ROLLBACK")
        raise
    finally:
        if foreign_keys:
            conn.execute("PRAGMA foreign_keys = ON")
    return True


def last_backup_created(db: Path) -> Path | None:
    """Most recent topics backup next to ``db`` (test/debug helper)."""
    pattern = f"{db.name}.topics-bak-*"
    backups = sorted(db.parent.glob(pattern))
    return backups[-1] if backups else None
