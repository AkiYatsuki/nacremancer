"""Session continuity load/save tests (isolated memory stores only)."""

import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from nacremancer.memory import Memory
from nacremancer.session.continuity import (
    SESSION_SCENE_TOPIC,
    SESSION_SUMMARY_TOPIC,
    load,
    save,
)
from nacremancer.session.session import Session


class ContinuityTest(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.path = Path(self._tmp.name) / "memory.sqlite3"
        self.memory = Memory(self.path)

    def tearDown(self) -> None:
        self.memory.close()
        self._tmp.cleanup()

    def test_load_empty_returns_none_pair(self):
        previous = load(self.memory, with_whom="subj_user")
        self.assertIsNone(previous.scene)
        self.assertIsNone(previous.summary)

    def test_load_without_memory_is_safe(self):
        previous = load(None, with_whom="subj_user")
        self.assertIsNone(previous.scene)
        self.assertIsNone(previous.summary)

    def test_save_skips_session_without_user_turns(self):
        session = Session("seed", scene_description="A quiet room")
        with patch("nacremancer.session.continuity.summarize_session") as summarize:
            save(self.memory, session, with_whom="subj_user")
        summarize.assert_not_called()
        self.assertEqual(self.memory.recall("", topic=SESSION_SCENE_TOPIC), [])

    def test_save_then_load_round_trip(self):
        session = Session("seed", scene_description="A quiet room", who="subj_user")
        # Two user turns: the first merges into the seed, so ``turns`` only
        # becomes 1 on the second (existing Session semantics).
        session.add_user("hey")
        session.add_assistant("hi")
        session.add_user("again")
        session.add_assistant("ok")
        with patch("nacremancer.session.continuity.summarize_session", return_value="We said hi."):
            save(self.memory, session, with_whom="subj_user")

        previous = load(self.memory, with_whom="subj_user")
        self.assertEqual(previous.scene, "A quiet room")
        self.assertEqual(previous.summary, "We said hi.")

        # Both entries carry the topic and the user subject.
        scene_entry = self.memory.recall("", topic=SESSION_SCENE_TOPIC)[0]
        summary_entry = self.memory.recall("", topic=SESSION_SUMMARY_TOPIC)[0]
        self.assertEqual(scene_entry.topic.name, SESSION_SCENE_TOPIC)
        self.assertEqual(summary_entry.topic.name, SESSION_SUMMARY_TOPIC)
        self.assertEqual(scene_entry.with_whom, "subj_user")
        self.assertEqual(summary_entry.with_whom, "subj_user")


if __name__ == "__main__":
    unittest.main()
