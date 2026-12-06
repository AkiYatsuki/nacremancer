"""Ticket #2: derived episodes must cite validated archive sources.

Red first: the ``memories`` / ``memory_sources`` schema and
``Memory.remember`` do not exist yet. Every derived memory records at least
one real source message (MEMORY.md §4.3, §4.4).
"""

import sqlite3
import tempfile
import unittest
from pathlib import Path

from brain.memory.writer import InvalidMemoryCandidate

from brain.memory import Memory
from brain.memory.models import MemoryCandidate


class TestEpisodeProvenance(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.db = Path(self._tmp.name) / "ani_memory.sqlite3"
        self.mem = Memory(self.db)
        self.user_msg = self.mem.record_message("s1", "user", "my model is Rocinante")
        self.bot_msg = self.mem.record_message("s1", "assistant", "noted")

    def tearDown(self) -> None:
        self.mem.close()
        self._tmp.cleanup()

    def test_episode_round_trips_with_source_ids_and_roles(self) -> None:
        memory_id = self.mem.remember(
            MemoryCandidate(
                kind="episode",
                content="We settled on the name Rocinante for the chat model.",
                source_message_ids=[self.user_msg, self.bot_msg],
                importance=4,
            )
        )

        record = self.mem.get_memory(memory_id)
        self.assertIsNotNone(record)
        self.assertEqual(record.kind, "episode")
        self.assertIn("Rocinante", record.content)
        self.assertEqual(record.importance, 4)
        self.assertEqual(record.status, "active")

        sources = self.mem.get_memory_sources(memory_id)
        self.assertEqual(
            {(s.message_id, s.role_at_source) for s in sources},
            {(self.user_msg, "user"), (self.bot_msg, "assistant")},
        )

    def test_remember_rejects_missing_sources(self) -> None:
        with self.assertRaises(InvalidMemoryCandidate):
            self.mem.remember(
                MemoryCandidate(
                    kind="episode", content="unsupported", source_message_ids=[]
                )
            )

    def test_remember_rejects_unknown_source_id(self) -> None:
        with self.assertRaises(InvalidMemoryCandidate):
            self.mem.remember(
                MemoryCandidate(
                    kind="episode",
                    content="cites a ghost",
                    source_message_ids=[self.user_msg, "does-not-exist"],
                )
            )
        with sqlite3.connect(self.db) as conn:
            count = conn.execute("SELECT COUNT(*) FROM memories").fetchone()[0]
        self.assertEqual(count, 0)

    def test_kind_is_limited_to_the_documented_vocabulary(self) -> None:
        with self.assertRaises(InvalidMemoryCandidate):
            self.mem.remember(
                MemoryCandidate(
                    kind="summary",
                    content="not a documented kind",
                    source_message_ids=[self.user_msg],
                )
            )

    def test_migration_creates_memories_and_sources_tables(self) -> None:
        with sqlite3.connect(self.db) as conn:
            tables = {
                row[0]
                for row in conn.execute(
                    "SELECT name FROM sqlite_master WHERE type = 'table'"
                )
            }
        self.assertIn("memories", tables)
        self.assertIn("memory_sources", tables)


class TestDuplicateFactProvenance(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.db = Path(self._tmp.name) / "ani_memory.sqlite3"
        self.mem = Memory(self.db)

    def tearDown(self) -> None:
        self.mem.close()
        self._tmp.cleanup()

    def _remember(
        self, message_id: str, content: str = "User mainly uses Logic."
    ) -> str:
        return self.mem.remember(
            MemoryCandidate(
                kind="fact",
                content=content,
                source_message_ids=[message_id],
                subject="daw",
                confidence="explicit",
            )
        )

    def test_confirmation_keeps_one_memory_and_records_both_sources(self) -> None:
        first_msg = self.mem.record_message("s1", "user", "I use Logic")
        second_msg = self.mem.record_message("s2", "user", "still Logic, yes")

        first = self._remember(first_msg)
        again = self._remember(second_msg, content="  user mainly uses   logic. ")

        self.assertEqual(first, again, "a confirming statement returns the existing id")
        self.assertEqual([r.id for r in self.mem.facts("daw")], [first])
        self.assertEqual(
            {s.message_id for s in self.mem.get_memory_sources(first)},
            {first_msg, second_msg},
            "provenance for the confirming message must not be dropped",
        )

    def test_same_message_processed_twice_does_not_duplicate_source(self) -> None:
        msg = self.mem.record_message("s1", "user", "I use Logic")

        first = self._remember(msg)
        again = self._remember(msg)

        self.assertEqual(first, again)
        sources = self.mem.get_memory_sources(first)
        self.assertEqual([s.message_id for s in sources], [msg])


if __name__ == "__main__":
    unittest.main()
