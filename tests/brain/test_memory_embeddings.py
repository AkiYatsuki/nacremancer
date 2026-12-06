"""Ticket #8: optional local embeddings combined with keyword recall.

The side index is rebuildable and strictly optional: with no embedder, or an
empty index, recall degrades to plain FTS5 (MEMORY.md §6.3, §10 Phase 4).
"""

import sqlite3
import tempfile
import unittest
from pathlib import Path

from brain.memory import Memory
from brain.memory.models import MemoryCandidate


class TopicEmbedder:
    """Tiny deterministic embedder: one axis per topic, for offline tests."""

    def embed(self, text: str) -> list[float]:
        lowered = text.lower()
        if any(word in lowered for word in ("forge", "rocinante", "ship", "call")):
            return [1.0, 0.0]
        return [0.0, 1.0]


class TestSemanticIndex(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.db = Path(self._tmp.name) / "ani_memory.sqlite3"

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def _seed(self, memory: Memory) -> str:
        msg = memory.record_message("s1", "user", "Forge named Rocinante")
        return memory.remember(
            MemoryCandidate(
                kind="episode",
                content="Forge named Rocinante.",
                source_message_ids=[msg],
            )
        )

    def _embedding_count(self) -> int:
        with sqlite3.connect(self.db) as conn:
            return conn.execute("SELECT COUNT(*) FROM memory_embeddings").fetchone()[0]

    def test_embeddings_stored_in_rebuildable_side_index(self) -> None:
        with Memory(self.db, embedder=TopicEmbedder()) as memory:
            self._seed(memory)
            self.assertEqual(self._embedding_count(), 1)
            self.assertEqual(memory.rebuild_semantic_index(), 1)
        self.assertEqual(self._embedding_count(), 1)

    def test_semantic_recall_finds_paraphrase_without_keyword_overlap(self) -> None:
        with Memory(self.db, embedder=TopicEmbedder()) as memory:
            memory_id = self._seed(memory)

            # No shared keywords: "what did we call that ship?"
            self.assertEqual(
                memory.recall("what did we call that ship?")[0].memory.id, memory_id
            )

    def test_recall_combines_keyword_and_semantic_and_degrades(self) -> None:
        with Memory(self.db) as plain:
            memory_id = self._seed(plain)
            # No embedder: keyword still works, semantic path is simply absent.
            self.assertEqual(plain.recall("Rocinante")[0].memory.id, memory_id)

        # An embedder with an empty side index must not break keyword recall.
        with Memory(self.db, embedder=TopicEmbedder()) as memory:
            self.assertEqual(memory.recall("Rocinante")[0].memory.id, memory_id)
            # Rebuilding the index enables the paraphrase path.
            self.assertEqual(memory.rebuild_semantic_index(), 1)
            self.assertEqual(
                memory.recall("what did we call that ship?")[0].memory.id, memory_id
            )


if __name__ == "__main__":
    unittest.main()
