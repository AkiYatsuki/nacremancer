"""Tests for the legacy string-topic -> Topic registry migration."""

from __future__ import annotations

import sqlite3
import tempfile
import unittest
from pathlib import Path

from nacremancer.memory import SQLite, list_topics
from nacremancer.memory.migrate_topics import (
    migrate_legacy_topics,
    needs_topic_migration,
)

_LEGACY_SCHEMA = """
CREATE TABLE nodes (
    id          TEXT PRIMARY KEY,
    type        TEXT NOT NULL,
    content     TEXT NOT NULL,
    topic       TEXT,
    keywords    TEXT NOT NULL DEFAULT '',
    with_whom   TEXT,
    happened_at TEXT,
    created_at  TEXT NOT NULL,
    confidence  REAL,
    updated_at  TEXT
);
CREATE INDEX idx_nodes_topic ON nodes(topic);
CREATE TABLE edges (
    source_id  TEXT NOT NULL,
    target_id  TEXT NOT NULL,
    kind       TEXT NOT NULL DEFAULT 'supports',
    created_at TEXT NOT NULL,
    PRIMARY KEY (source_id, target_id, kind),
    FOREIGN KEY (source_id) REFERENCES nodes(id) ON DELETE CASCADE,
    FOREIGN KEY (target_id) REFERENCES nodes(id) ON DELETE CASCADE
);
"""


def _legacy_db(path: Path) -> None:
    conn = sqlite3.connect(path)
    conn.executescript(_LEGACY_SCHEMA)
    conn.executemany(
        "INSERT INTO nodes (id, type, content, topic, created_at) "
        "VALUES (?, 'fact', ?, ?, ?)",
        [
            ("f1", "User plays guitar.", "🎸 Music", "2026-12-07T10:00:00+00:00"),
            ("f2", "User loves jazz.", "🎵 music", "2026-12-07T10:01:00+00:00"),
            ("f3", "User's sister visits.", "Family", "2026-12-07T10:02:00+00:00"),
            ("f4", "Untopiced note.", None, "2026-12-07T10:03:00+00:00"),
            ("f5", "In bed.", "session_scene", "2026-12-07T10:04:00+00:00"),
        ],
    )
    conn.execute(
        "INSERT INTO edges (source_id, target_id, kind, created_at) "
        "VALUES ('f1', 'f2', 'supports', '2026-12-07T10:01:00+00:00')"
    )
    conn.commit()
    conn.close()


class TopicMigrationTestCase(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.path = Path(self._tmp.name) / "memory.sqlite3"
        _legacy_db(self.path)

    def tearDown(self) -> None:
        self._tmp.cleanup()


class TestSchemaMigration(TopicMigrationTestCase):
    def test_migrates_topics_emoji_duplicates_and_references(self):
        store = SQLite(self.path)
        try:
            nodes = {
                node_id: store.get_node(node_id)
                for node_id in ("f1", "f2", "f3", "f4", "f5")
            }
            self.assertEqual(nodes["f1"].topic_id, nodes["f2"].topic_id)
            self.assertEqual(nodes["f1"].topic.name, "Music")
            self.assertEqual(nodes["f1"].topic.emoji, "🎸")
            self.assertEqual(nodes["f3"].topic.name, "Family")
            self.assertEqual(nodes["f3"].topic.emoji, "🏠")
            self.assertIsNone(nodes["f4"].topic_id)
            self.assertEqual(nodes["f5"].topic.name, "session_scene")
            # Exact-normalized duplicates consolidate to one row.
            topics = store.list_topics(limit=20)
            self.assertEqual([t.normalized for t in topics].count("music"), 1)
            # Continuity topics stay out of ordinary candidates.
            self.assertEqual(
                [t.normalized for t in list_topics(store)],
                ["family", "music"],
            )
            # Edges survive and point at the same nodes.
            self.assertEqual(len(store.list_edges()), 1)
        finally:
            store.close()

    def test_already_migrated_database_has_new_schema(self):
        SQLite(self.path).close()
        store = SQLite(self.path, read_only=True)
        try:
            columns = {
                row[1]
                for row in store._conn.execute("PRAGMA table_info(nodes)").fetchall()
            }
            self.assertIn("topic_id", columns)
            self.assertNotIn("topic", columns)
        finally:
            store.close()

    def test_backup_is_created_before_migration(self):
        SQLite(self.path).close()
        backups = list(self.path.parent.glob(f"{self.path.name}.topics-bak-*"))
        self.assertEqual(len(backups), 1)
        backup = sqlite3.connect(f"file:{backups[0]}?mode=ro", uri=True)
        try:
            columns = {row[1] for row in backup.execute("PRAGMA table_info(nodes)")}
            topic = backup.execute(
                "SELECT topic FROM nodes WHERE id = 'f1'"
            ).fetchone()[0]
        finally:
            backup.close()
        self.assertIn("topic", columns)
        self.assertNotIn("topic_id", columns)
        self.assertEqual(topic, "🎸 Music")

    def test_v2_topics_without_emoji_get_backfilled_once(self):
        SQLite(self.path).close()
        conn = sqlite3.connect(self.path)
        conn.execute("UPDATE topics SET emoji = NULL WHERE normalized = 'family'")
        conn.execute("PRAGMA user_version = 2")
        conn.commit()
        conn.close()

        store = SQLite(self.path)
        try:
            family = store.get_topic_by_normalized("family")
            self.assertEqual(family.emoji, "🏠")
        finally:
            store.close()

    def test_running_migration_twice_is_safe(self):
        SQLite(self.path).close()
        conn = sqlite3.connect(self.path)
        try:
            self.assertFalse(needs_topic_migration(conn))
            self.assertFalse(migrate_legacy_topics(conn, self.path, backup=False))
            topic_count = conn.execute("SELECT COUNT(*) FROM topics").fetchone()[0]
        finally:
            conn.close()
        SQLite(self.path).close()
        store = SQLite(self.path, read_only=True)
        try:
            self.assertEqual(len(store.list_topics(limit=20)), 3)
        finally:
            store.close()
        self.assertEqual(topic_count, 3)

    def test_rollback_leaves_legacy_schema_when_migration_fails(self):
        conn = sqlite3.connect(self.path)
        conn.row_factory = sqlite3.Row
        conn.executescript(
            """
            CREATE TABLE topics (
                id TEXT PRIMARY KEY,
                name TEXT NOT NULL,
                emoji TEXT,
                normalized TEXT NOT NULL UNIQUE
            );
            CREATE TRIGGER reject_topic BEFORE INSERT ON topics
            BEGIN SELECT RAISE(ABORT, 'simulated failure'); END;
            """
        )
        try:
            with self.assertRaises(sqlite3.IntegrityError):
                migrate_legacy_topics(conn, self.path, backup=False)
            columns = {row[1] for row in conn.execute("PRAGMA table_info(nodes)")}
            topic = conn.execute("SELECT topic FROM nodes WHERE id = 'f1'").fetchone()[
                0
            ]
            topic_count = conn.execute("SELECT COUNT(*) FROM topics").fetchone()[0]
        finally:
            conn.close()
        self.assertIn("topic", columns)
        self.assertNotIn("topic_id", columns)
        self.assertEqual(topic, "🎸 Music")
        self.assertEqual(topic_count, 0)


if __name__ == "__main__":
    unittest.main()
