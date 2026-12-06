"""Working state (§3.3, §9): ephemeral, replaceable, and injectable."""

import tempfile
import unittest
from pathlib import Path

from brain.memory import Memory, WorkingState
from brain.memory.context import build_session_state_context


class TestWorkingState(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.mem = Memory(Path(self._tmp.name) / "ani_memory.sqlite3")

    def tearDown(self) -> None:
        self.mem.close()
        self._tmp.cleanup()

    def test_unknown_session_returns_empty_state(self) -> None:
        state = self.mem.get_session_state("never-seen")
        self.assertEqual(state, WorkingState())

    def test_update_round_trips_and_stamps_updated_at(self) -> None:
        self.mem.update_session_state(
            "s1",
            WorkingState(
                topic="cache latency",
                active_project="ani-forge",
                unresolved_question="why the prefill spike?",
                near_term_plan="run the benchmark",
                recent_context="we traced eviction",
            ),
        )

        state = self.mem.get_session_state("s1")
        self.assertEqual(state.topic, "cache latency")
        self.assertEqual(state.active_project, "ani-forge")
        self.assertEqual(state.unresolved_question, "why the prefill spike?")
        self.assertEqual(state.near_term_plan, "run the benchmark")
        self.assertEqual(state.recent_context, "we traced eviction")
        self.assertIsNotNone(state.updated_at)

    def test_update_replaces_previous_state(self) -> None:
        self.mem.update_session_state("s1", WorkingState(topic="old topic"))
        self.mem.update_session_state("s1", WorkingState(topic="new topic"))

        state = self.mem.get_session_state("s1")
        self.assertEqual(state.topic, "new topic")
        self.assertIsNone(state.active_project)

    def test_state_renders_as_labelled_context_slot(self) -> None:
        block = build_session_state_context(
            WorkingState(topic="cache latency", near_term_plan="run the benchmark")
        )
        self.assertIn("<session_state>", block)
        self.assertIn("topic: cache latency", block)
        self.assertIn("near_term_plan: run the benchmark", block)
        self.assertIn("</session_state>", block)
        self.assertEqual(build_session_state_context(WorkingState()), "")


if __name__ == "__main__":
    unittest.main()
