import sqlite3
import tempfile
import threading
import unittest
from pathlib import Path

from brain. import Memory


class MemoryTestCase(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.path = Path(self._tmp.name) / "memory.sqlite3"
        self.memory = Memory(self.path)

    def tearDown(self) -> None:
        self.memory.close()
        self._tmp.cleanup()


class TestReadOnly(unittest.TestCase):
    def test_missing_db_is_not_created(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "nested" / "memory.sqlite3"
            with self.assertRaises(FileNotFoundError):
                Memory(path, read_only=True)
            self.assertFalse(path.parent.exists())

    def test_existing_db_reads_without_writing(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "memory.sqlite3"
            writable = Memory(path)
            writable.remember("User likes jazz.")
            writable.close()
            before = path.read_bytes()

            read_only = Memory(path, read_only=True)
            try:
                self.assertEqual(len(read_only.recall("jazz")), 1)
                with self.assertRaises(sqlite3.OperationalError):
                    read_only.remember("should fail")
            finally:
                read_only.close()
            self.assertEqual(path.read_bytes(), before)

    def test_read_only_recalls_database_from_older_schema(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "memory.sqlite3"
            conn = sqlite3.connect(path)
            conn.executescript(
                """
                CREATE TABLE memory_entries (
                    id TEXT PRIMARY KEY,
                    content TEXT NOT NULL,
                    topic TEXT,
                    keywords TEXT NOT NULL DEFAULT '',
                    with_whom TEXT,
                    happened_at TEXT NOT NULL,
                    recorded_at TEXT NOT NULL
                );
                CREATE VIRTUAL TABLE memory_entry_fts USING fts5(
                    content, topic, keywords,
                    content='memory_entries', content_rowid='rowid'
                );
                CREATE TRIGGER memory_entries_ai AFTER INSERT ON memory_entries BEGIN
                    INSERT INTO memory_entry_fts(rowid, content, topic, keywords)
                    VALUES (new.rowid, new.content, new.topic, new.keywords);
                END;
                PRAGMA user_version = 7;
                INSERT INTO memory_entries VALUES (
                    'm1', 'User likes jazz.', 'music', '', 'subj_user',
                    '2026-12-07T10:00:00+00:00', '2026-12-07T10:00:00+00:00'
                );
                """
            )
            conn.commit()
            conn.close()

            read_only = Memory(path, read_only=True)
            try:
                entries = read_only.recall("jazz", with_whom="subj_user")
                self.assertEqual([e.content for e in entries], ["User likes jazz."])
                self.assertIsNone(entries[0].subject)
                recent = read_only.recall("", with_whom="subj_user")
                self.assertEqual([e.content for e in recent], ["User likes jazz."])
            finally:
                read_only.close()


class TestRemember(MemoryTestCase):
    def test_round_trip_keeps_fields(self):
        memory_id = self.memory.remember(
            "We fixed the TTS cut-off by disabling auto-flush.",
            topic="voice",
            keywords=["TTS", "cut-off"],
            with_whom="subj_user",
            happened_at="2026-12-07T10:00:00+00:00",
        )

        entry = self.memory.recall("TTS")[0]

        self.assertEqual(entry.id, memory_id)
        self.assertEqual(entry.topic, "voice")
        self.assertEqual(entry.keywords, ("TTS", "cut-off"))
        self.assertEqual(entry.with_whom, "subj_user")
        self.assertEqual(entry.happened_at, "2026-12-07T10:00:00+00:00")
        self.assertIn("auto-flush", entry.content)

    def test_keywords_are_cleaned_and_deduped(self):
        self.memory.remember("A note", keywords=["TTS", " TTS ", "", "voice"])
        entry = self.memory.recall("note")[0]
        self.assertEqual(entry.keywords, ("TTS", "voice"))

    def test_string_keywords_are_split(self):
        self.memory.remember("A note", keywords="TTS voice")
        entry = self.memory.recall("note")[0]
        self.assertEqual(entry.keywords, ("TTS", "voice"))

    def test_empty_content_is_rejected(self):
        with self.assertRaises(ValueError):
            self.memory.remember("   ")

    def test_timestamps_default_to_now(self):
        self.memory.remember("A note")
        entry = self.memory.recall("note")[0]
        self.assertTrue(entry.happened_at)
        self.assertTrue(entry.recorded_at)


class TestPersistence(unittest.TestCase):
    def test_entries_survive_reopen(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "memory.sqlite3"
            with Memory(path) as memory:
                memory_id = memory.remember(
                    "Rocinante is the chat model.", topic="models"
                )
            with Memory(path) as memory:
                entries = memory.recall("Rocinante")
                self.assertEqual([entry.id for entry in entries], [memory_id])


class TestRecentByPerson(MemoryTestCase):
    def test_empty_query_returns_recent_for_person(self):
        self.memory.remember(
            "Talked about music.",
            with_whom="subj_user",
            happened_at="2026-12-07T10:00:00+00:00",
        )
        self.memory.remember(
            "Talked about code.",
            with_whom="subj_other",
            happened_at="2026-12-07T11:00:00+00:00",
        )
        self.memory.remember(
            "Talked about dinner.",
            with_whom="subj_user",
            happened_at="2026-12-07T12:00:00+00:00",
        )

        entries = self.memory.recall(with_whom="subj_user", limit=5)

        self.assertEqual(
            [entry.content for entry in entries],
            ["Talked about dinner.", "Talked about music."],
        )

    def test_empty_query_without_person_abstains(self):
        self.memory.remember("Talked about music.", with_whom="subj_user")
        self.assertEqual(self.memory.recall(), [])


class TestMigration(unittest.TestCase):
    def test_opens_alongside_legacy_tables(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "legacy.sqlite3"
            conn = sqlite3.connect(path)
            conn.execute("CREATE TABLE memories (id TEXT PRIMARY KEY, content TEXT)")
            conn.execute("CREATE VIRTUAL TABLE memory_fts USING fts5(content, subject)")
            conn.execute("PRAGMA user_version = 6")
            conn.commit()
            conn.close()

            with Memory(path) as memory:
                memory.remember("A new lightweight note.")
                entries = memory.recall("lightweight")
                self.assertEqual(len(entries), 1)

    def test_concurrent_openers_migrate_once(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "legacy.sqlite3"
            conn = sqlite3.connect(path)
            conn.execute("CREATE TABLE memories (id TEXT PRIMARY KEY, content TEXT)")
            conn.execute("PRAGMA user_version = 6")
            conn.commit()
            conn.close()

            barrier = threading.Barrier(4)
            errors: list[BaseException] = []

            def open_memory() -> None:
                barrier.wait()
                try:
                    with Memory(path):
                        pass
                except BaseException as exc:  # pragma: no cover - assertion below
                    errors.append(exc)

            threads = [threading.Thread(target=open_memory) for _ in range(4)]
            for thread in threads:
                thread.start()
            for thread in threads:
                thread.join()

            self.assertEqual(errors, [])
            with sqlite3.connect(path) as conn:
                version = conn.execute("PRAGMA user_version").fetchone()[0]
            self.assertEqual(version, 17)


if __name__ == "__main__":
    unittest.main()
