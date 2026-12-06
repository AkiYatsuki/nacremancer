"""Tickets #5/#6: facts, temporal validity, supersession, and conflicts.

``supersede`` must never delete or rewrite the old fact; conflicting records
stay separate (MEMORY.md §4.4, §4.5).
"""

import tempfile
import unittest
from pathlib import Path

from brain.memory import Memory
from brain.memory.models import MemoryCandidate


class TestFactsTemporal(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.mem = Memory(Path(self._tmp.name) / "ani_memory.sqlite3")
        self.msg = self.mem.record_message("s1", "user", "I use Logic")

    def tearDown(self) -> None:
        self.mem.close()
        self._tmp.cleanup()

    def _fact(self, content: str, **kwargs) -> str:
        return self.mem.remember(
            MemoryCandidate(
                kind="fact",
                content=content,
                source_message_ids=[self.msg],
                subject="daw",
                **kwargs,
            )
        )

    def test_fact_persists_confidence_status_and_validity(self) -> None:
        fact_id = self._fact(
            "User mainly uses Logic.",
            confidence="explicit",
            valid_from="2025-01",
        )
        record = self.mem.get_memory(fact_id)
        self.assertEqual(record.kind, "fact")
        self.assertEqual(record.confidence, "explicit")
        self.assertEqual(record.status, "active")
        self.assertEqual(record.valid_from, "2025-01")
        self.assertIsNone(record.valid_until)

    def test_supersede_marks_old_without_deleting_or_rewriting(self) -> None:
        old_id = self._fact("User mainly uses Logic.", valid_from="2025-01")
        new_id = self._fact("User now mainly uses Ableton.", valid_from="2026-08")

        self.mem.supersede(old_id, new_id)

        old = self.mem.get_memory(old_id)
        self.assertIsNotNone(old, "superseded fact must remain stored")
        self.assertEqual(old.status, "superseded")
        self.assertEqual(old.content, "User mainly uses Logic.")
        self.assertEqual(old.valid_until, "2026-08")
        # Provenance survives supersession.
        self.assertEqual(self.mem.get_memory_sources(old_id)[0].message_id, self.msg)

        new = self.mem.get_memory(new_id)
        self.assertEqual(new.status, "active")

    def test_supersede_rejects_unknown_ids(self) -> None:
        fact_id = self._fact("User mainly uses Logic.")
        with self.assertRaises(ValueError):
            self.mem.supersede(fact_id, "missing")
        with self.assertRaises(ValueError):
            self.mem.supersede("missing", fact_id)

    def test_duplicate_fact_is_resolved_by_keeping_one(self) -> None:
        first = self._fact("User mainly uses Logic.")
        again = self._fact("  user mainly uses   logic. ")

        self.assertEqual(first, again, "duplicate returns the existing memory id")
        self.assertEqual([r.id for r in self.mem.facts("daw")], [first])

    def test_conflicting_facts_are_kept_separate(self) -> None:
        logic = self._fact("User mainly uses Logic.")
        ableton = self._fact("User mainly uses Ableton.")

        ids = {record.id for record in self.mem.facts("daw")}
        self.assertEqual(ids, {logic, ableton})

    def test_uncertain_conflicts_are_not_merged(self) -> None:
        one = self._fact("User may use Logic.", confidence="uncertain")
        two = self._fact("User may use Ableton.", confidence="uncertain")

        ids = {record.id for record in self.mem.facts("daw")}
        self.assertEqual(ids, {one, two})

    def test_now_and_previously_return_the_right_version(self) -> None:
        old_id = self._fact("User mainly uses Logic.", valid_from="2025-01")
        new_id = self._fact("User now mainly uses Ableton.", valid_from="2026-08")
        self.mem.supersede(old_id, new_id)

        now = [record.id for record in self.mem.facts("daw", when="now")]
        previously = [record.id for record in self.mem.facts("daw", when="previously")]

        self.assertEqual(now, [new_id])
        self.assertEqual(previously, [old_id])

    def test_facts_rejects_unknown_when(self) -> None:
        with self.assertRaises(ValueError):
            self.mem.facts("daw", when="future")

    def test_superseded_fact_is_not_recalled_as_current(self) -> None:
        old_id = self._fact("User mainly uses Logic.", valid_from="2025-01")
        new_id = self._fact("User now mainly uses Ableton.", valid_from="2026-08")
        self.mem.supersede(old_id, new_id)

        logic_hits = {r.memory.id for r in self.mem.recall("Logic")}
        ableton_hits = {r.memory.id for r in self.mem.recall("Ableton")}

        self.assertNotIn(old_id, logic_hits)
        self.assertIn(new_id, ableton_hits)


if __name__ == "__main__":
    unittest.main()
