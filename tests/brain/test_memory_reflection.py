"""Ticket #7: reflections cite multiple source episodes and never overwrite.

A reflection is an interpretation over at least two episodes. It is appended:
source messages and explicit facts stay byte-for-byte unchanged, and the
supporting episodes remain retrievable (MEMORY.md §3.2, §10 Phase 3).
"""

import tempfile
import unittest
from pathlib import Path

from brain.memory import Memory
from brain.memory.models import MemoryCandidate
from brain.memory.writer import InvalidMemoryCandidate


class TestReflections(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.mem = Memory(Path(self._tmp.name) / "ani_memory.sqlite3")
        self.m1 = self.mem.record_message(
            "s1", "user", "I want to understand the trace"
        )
        self.m2 = self.mem.record_message("s1", "user", "show me the cache eviction")
        self.m3 = self.mem.record_message("s1", "assistant", "here is the trace")
        self.ep1 = self.mem.remember(
            MemoryCandidate(
                kind="episode",
                content="We traced the prefill delay together.",
                source_message_ids=[self.m1],
            )
        )
        self.ep2 = self.mem.remember(
            MemoryCandidate(
                kind="episode",
                content="We inspected the cache eviction together.",
                source_message_ids=[self.m2],
            )
        )

    def tearDown(self) -> None:
        self.mem.close()
        self._tmp.cleanup()

    def _reflection(self, **kwargs) -> str:
        return self.mem.remember(
            MemoryCandidate(
                kind="reflection",
                content="The user values understanding the implementation.",
                source_message_ids=[self.m1, self.m2],
                confidence="inferred",
                **kwargs,
            )
        )

    def test_reflection_requires_two_source_episodes(self) -> None:
        with self.assertRaises(InvalidMemoryCandidate):
            self._reflection(source_memory_ids=[self.ep1])

    def test_reflection_must_link_episodes_not_other_kinds(self) -> None:
        fact = self.mem.remember(
            MemoryCandidate(
                kind="fact",
                content="User cares about internals.",
                source_message_ids=[self.m3],
                subject="preference",
            )
        )
        with self.assertRaises(InvalidMemoryCandidate):
            self._reflection(source_memory_ids=[self.ep1, fact])

    def test_reflection_links_two_episodes_and_is_retrievable(self) -> None:
        reflection_id = self._reflection(source_memory_ids=[self.ep1, self.ep2])

        linked = {record.id for record in self.mem.get_memory_links(reflection_id)}
        self.assertEqual(linked, {self.ep1, self.ep2})

        results = self.mem.recall("understanding implementation")
        self.assertIn(reflection_id, [result.memory.id for result in results])
        reflection = next(r for r in results if r.memory.id == reflection_id)
        self.assertEqual(reflection.memory.kind, "reflection")
        self.assertEqual(
            {source.message_id for source in reflection.sources},
            {self.m1, self.m2},
        )

    def test_reflection_does_not_overwrite_sources_or_facts(self) -> None:
        fact = self.mem.remember(
            MemoryCandidate(
                kind="fact",
                content="User wants the trace.",
                source_message_ids=[self.m1],
                subject="preference",
            )
        )
        fact_before = self.mem.get_memory(fact)
        messages_before = self.mem.get_messages("s1")

        self._reflection(source_memory_ids=[self.ep1, self.ep2])

        self.assertEqual(self.mem.get_memory(fact), fact_before)
        self.assertEqual(self.mem.get_messages("s1"), messages_before)


if __name__ == "__main__":
    unittest.main()
