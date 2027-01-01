"""Tests for ``guard_sentence``: the pure per-sentence routing pipeline."""

import unittest

from nacremancer.language.output_guard import guard_sentence, strip_actions


class GuardSentenceTest(unittest.TestCase):
    def test_action_stripping_feeds_tts_not_history(self):
        verdict = guard_sentence("*waves* Hello there.")
        self.assertEqual(verdict.kind, "speak")
        self.assertIn("waves", verdict.text)
        self.assertEqual(verdict.said, "Hello there.")

    def test_action_only_sentence_is_silent(self):
        verdict = guard_sentence("*nods*")
        self.assertEqual(verdict.kind, "silent")
        self.assertEqual(verdict.text, "*nods*")
        self.assertEqual(verdict.said, "")

    def test_degenerate_sentence_is_rejected(self):
        verdict = guard_sentence("••••••••••")
        self.assertEqual(verdict.kind, "reject")
        self.assertEqual(verdict.text, "")
        self.assertEqual(verdict.said, "")

    def test_strip_actions_removes_markup(self):
        self.assertEqual(strip_actions("*smiles* hi *again*"), "hi")
        self.assertEqual(strip_actions(" lone * star "), "lone  star")


if __name__ == "__main__":
    unittest.main()
