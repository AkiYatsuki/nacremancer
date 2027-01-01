import tempfile
import unittest
from pathlib import Path

from nacremancer.memory import Memory
from nacremancer.runtime.recall_context import (
    build_recalled_context,
    estimate_tokens,
    inject_recall,
)


class TestContextAssembly(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.memory = Memory(Path(self._tmp.name) / "memory.sqlite3")

    def tearDown(self) -> None:
        self.memory.close()
        self._tmp.cleanup()

    def _entry(self, content="We fixed the TTS cut-off.", **kwargs):
        self.memory.remember(content, **kwargs)
        return self.memory.recall("fixed", with_whom=kwargs.get("with_whom"))[0]

    def test_labels_include_time_topic_and_person(self):
        entry = self._entry(
            topic="voice",
            with_whom="subj_user",
            happened_at="2026-12-07T10:00:00+00:00",
        )

        block = build_recalled_context([entry], token_budget=1000)

        self.assertIn("<recalled_context>", block)
        self.assertIn("2026-12-07T10:00:00+00:00", block)
        self.assertIn("topic: voice", block)
        self.assertIn("with: subj_user", block)
        self.assertIn("We fixed the TTS cut-off.", block)
        self.assertIn("</recalled_context>", block)

    def test_token_budget_can_drop_everything(self):
        entry = self._entry()
        self.assertEqual(build_recalled_context([entry], token_budget=5), "")

    def test_content_already_in_recent_history_is_skipped(self):
        entry = self._entry()
        block = build_recalled_context(
            [entry],
            token_budget=1000,
            recent_messages=[{"role": "user", "content": entry.content}],
        )
        self.assertEqual(block, "")

    def test_estimate_tokens_counts_cjk_higher(self):
        self.assertGreater(estimate_tokens("语音断流"), estimate_tokens("voice"))


class TestInjection(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.memory = Memory(Path(self._tmp.name) / "memory.sqlite3")

    def tearDown(self) -> None:
        self.memory.close()
        self._tmp.cleanup()

    def test_recall_rides_on_the_preceding_assistant_turn(self):
        self.memory.remember("We fixed the TTS cut-off.")
        entries = self.memory.recall("TTS")
        messages = [
            {"role": "user", "content": "persona seed"},
            {"role": "assistant", "content": "Hi."},
            {"role": "user", "content": "How is the TTS work going?"},
        ]

        output = inject_recall(messages, entries, token_budget=1000)

        self.assertIn("<recalled_context>", output[1]["content"])
        self.assertEqual(output[2], messages[2])
        self.assertEqual(output[0], messages[0])
        self.assertNotIn("<recalled_context>", messages[1]["content"])

    def test_no_assistant_carrier_leaves_messages_unchanged(self):
        self.memory.remember("We fixed the TTS cut-off.")
        entries = self.memory.recall("TTS")
        messages = [{"role": "user", "content": "How is the TTS work going?"}]

        output = inject_recall(messages, entries, token_budget=1000)

        self.assertEqual(output, messages)


if __name__ == "__main__":
    unittest.main()
