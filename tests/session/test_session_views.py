"""Tests for the record/window split in Session.

``messages`` is the LLM window (batch-trimmed); ``transcript`` is the full
append-only record (never trimmed, released by ``reset``). These are pure
in-memory checks, so no real store under ``data/`` is ever touched.
"""

import unittest

from nacremancer.session.session import Session


class TestWindowVsTranscript(unittest.TestCase):
    def _greeted(self, high_water: int = 6) -> Session:
        # A greeted session always has an opening assistant turn before the
        # first real user input (otherwise the first input merges into the seed).
        session = Session("seed", max_messages=4, high_water=high_water)
        session.add_assistant("opening")
        return session

    def _fill(self, session: Session, rounds: int) -> None:
        for i in range(rounds):
            session.add_user(f"u{i}")
            session.add_assistant(f"a{i}")

    def test_trim_shrinks_window_but_not_transcript(self):
        session = self._greeted()
        self._fill(session, 10)  # seed + opening + 20 turns
        self.assertEqual(len(session.transcript), 22)

        session.trim()

        # The record keeps everything; only the window is trimmed.
        self.assertEqual(len(session.transcript), 22)
        self.assertLessEqual(len(session.messages), 5)  # seed + <= 4 messages
        self.assertEqual(session.messages[0], session.transcript[0])  # seed kept

    def test_context_reads_full_record_after_trim(self):
        session = self._greeted()
        self._fill(session, 10)
        session.trim()

        view = session.context(rounds=3)
        self.assertEqual(len(view), 6)  # 3 rounds, taken from the transcript
        self.assertEqual(view[-1]["content"], "a9")

    def test_reset_releases_window_and_transcript(self):
        session = Session("seed")
        session.add_user("hi")
        session.add_assistant("yo")

        session.reset()

        self.assertEqual(session.messages, [])
        self.assertEqual(session.transcript, [])

    def test_transcript_is_a_copy(self):
        session = Session("seed")
        session.add_assistant("opening")
        session.add_user("x")

        view = session.transcript
        view.clear()

        self.assertEqual(len(session.transcript), 3)  # internal record untouched

    def test_user_merge_stays_consistent_in_both_views(self):
        session = Session("seed")
        session.add_assistant("opening")
        # Two user turns with no assistant reply between them must merge.
        session.add_user("first")
        session.add_user("second")

        self.assertEqual(session.messages[-1], session.transcript[-1])
        self.assertIn("first", session.transcript[-1]["content"])
        self.assertIn("second", session.transcript[-1]["content"])


if __name__ == "__main__":
    unittest.main()
