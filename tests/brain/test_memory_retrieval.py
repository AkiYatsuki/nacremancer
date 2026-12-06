"""Ticket #3: FTS5 recall over derived memories (MEMORY.md §6.1).

Keyword-only: no embeddings, but every result carries source metadata so a
named event from an earlier session can be traced back to its messages.
"""

import tempfile
import unittest
from pathlib import Path

from brain.memory import Memory
from brain.memory.models import MemoryCandidate


class TestFtsRecall(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.mem = Memory(Path(self._tmp.name) / "ani_memory.sqlite3")

    def tearDown(self) -> None:
        self.mem.close()
        self._tmp.cleanup()

    def _episode(self, session: str, text: str, content: str) -> str:
        message_id = self.mem.record_message(session, "user", text)
        return self.mem.remember(
            MemoryCandidate(
                kind="episode",
                content=content,
                source_message_ids=[message_id],
            )
        )

    def test_recall_returns_ranked_memories_with_sources(self) -> None:
        target = self._episode(
            "s1",
            "we traced the long prefill delay to cache eviction",
            "We traced a recurring long prefill delay to cache eviction.",
        )
        self._episode(
            "s1",
            "the goth persona likes late night talks",
            "Ani and the user talk late at night.",
        )

        results = self.mem.recall("prefill delay cache", limit=5)

        self.assertTrue(results)
        self.assertEqual(results[0].memory.id, target)
        self.assertEqual(results[0].memory.kind, "episode")
        self.assertTrue(results[0].sources)
        self.assertEqual(results[0].sources[0].role_at_source, "user")

    def test_index_is_populated_on_write(self) -> None:
        message_id = self.mem.record_message("s2", "user", "the project is Rocinante")
        memory_id = self.mem.remember(
            MemoryCandidate(
                kind="episode",
                content="The project name is Rocinante.",
                source_message_ids=[message_id],
            )
        )
        self.assertEqual(
            [r.memory.id for r in self.mem.recall("Rocinante")], [memory_id]
        )

    def test_index_is_rebuildable(self) -> None:
        memory_id = self._episode(
            "s3", "named event: the forge", "The forge was named."
        )

        self.mem.rebuild_index()

        self.assertEqual([r.memory.id for r in self.mem.recall("forge")], [memory_id])

    def test_unknown_query_returns_nothing(self) -> None:
        self._episode("s4", "something", "Something durable happened.")
        self.assertEqual(self.mem.recall("nonexistentterm"), [])

    def test_cjk_substring_fallback(self) -> None:
        message_id = self.mem.record_message("s5", "user", "我们给项目起名罗西南特")
        memory_id = self.mem.remember(
            MemoryCandidate(
                kind="episode",
                content="我们给项目起名罗西南特。",
                source_message_ids=[message_id],
            )
        )

        # FTS5 does not split CJK runs; the substring fallback must still find it.
        self.assertIn(memory_id, [r.memory.id for r in self.mem.recall("罗西南特")])


if __name__ == "__main__":
    unittest.main()
