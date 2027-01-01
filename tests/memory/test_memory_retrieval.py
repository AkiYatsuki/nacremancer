import tempfile
import unittest
from pathlib import Path

from nacremancer.memory import Memory


class MemoryTestCase(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.memory = Memory(Path(self._tmp.name) / "memory.sqlite3")

    def tearDown(self) -> None:
        self.memory.close()
        self._tmp.cleanup()


class TestKeywordRecall(MemoryTestCase):
    def test_content_is_searchable(self):
        memory_id = self.memory.remember("Ani edits code in Neovim every evening.")
        self.memory.remember("We talked about dinner.")

        entries = self.memory.recall("Neovim editor")

        self.assertEqual([entry.id for entry in entries], [memory_id])

    def test_topic_and_keywords_are_searchable(self):
        memory_id = self.memory.remember(
            "A long debugging session.", topic="voice", keywords=["TTS"]
        )
        entries = self.memory.recall("TTS")
        self.assertEqual([entry.id for entry in entries], [memory_id])

    def test_queries_with_no_content_terms_abstain(self):
        self.memory.remember("Anything at all.")
        self.assertEqual(self.memory.recall("the and of"), [])

    def test_limit_is_respected(self):
        for index in range(5):
            self.memory.remember(f"Our project note number {index}.")
        self.assertEqual(len(self.memory.recall("project", limit=2)), 2)

    def test_identical_memories_do_not_crowd_out_the_limit(self):
        for _ in range(3):
            self.memory.remember(
                "User is anxious about an upcoming 408 exam.",
                with_whom="subj_user",
            )
        detailed = self.memory.remember(
            "User is studying operating systems for the 408 exam.",
            with_whom="subj_user",
        )

        entries = self.memory.recall("exam", limit=2, with_whom="subj_user")

        self.assertEqual(len(entries), 2)
        self.assertIn(detailed, [entry.id for entry in entries])
        self.assertEqual(len({entry.content for entry in entries}), 2)

    def test_unrelated_memories_are_gated_out(self):
        self.memory.remember("We fixed the audio pipeline.")
        self.memory.remember("The cat slept on the keyboard.")

        self.assertEqual(self.memory.recall("zebra quantum telescope"), [])

    def test_meta_question_falls_back_to_recent_person_memories(self):
        recent = self.memory.remember(
            "We talked about the 408 exam.", with_whom="subj_user"
        )
        self.memory.remember("Unrelated other-person note.", with_whom="subj_other")

        entries = self.memory.recall(
            "so do you remember what we were talking last time",
            with_whom="subj_user",
        )

        self.assertEqual([entry.id for entry in entries], [recent])


class TestCjkFallback(MemoryTestCase):
    def test_chinese_content_is_searchable(self):
        memory_id = self.memory.remember("我们一起修好了语音断流的问题。")
        entries = self.memory.recall("语音断流")
        self.assertEqual([entry.id for entry in entries], [memory_id])


class TestPersonScopedRecall(MemoryTestCase):
    def test_person_filter_applies_to_keyword_search(self):
        mine = self.memory.remember("We discussed music.", with_whom="subj_user")
        self.memory.remember("We discussed music.", with_whom="subj_other")

        entries = self.memory.recall("music", with_whom="subj_user")

        self.assertEqual([entry.id for entry in entries], [mine])


class TestTopicScopedRecall(MemoryTestCase):
    def test_empty_query_returns_latest_entry_for_topic(self):
        self.memory.remember(
            "We made pasta.",
            topic="session_summary",
            with_whom="subj_user",
            happened_at="2026-12-07T10:00:00+00:00",
        )
        latest = self.memory.remember(
            "We went to bed early.",
            topic="session_summary",
            with_whom="subj_user",
            happened_at="2026-12-08T10:00:00+00:00",
        )
        self.memory.remember(
            "In the kitchen.",
            topic="session_scene",
            with_whom="subj_user",
            happened_at="2026-12-08T11:00:00+00:00",
        )

        entries = self.memory.recall(
            "", limit=1, with_whom="subj_user", topic="session_summary"
        )

        self.assertEqual([entry.id for entry in entries], [latest])

    def test_topic_filter_applies_to_keyword_search(self):
        mine = self.memory.remember(
            "We discussed music.", topic="session_summary", with_whom="subj_user"
        )
        self.memory.remember(
            "We discussed music.", topic="preference", with_whom="subj_user"
        )

        entries = self.memory.recall(
            "music", with_whom="subj_user", topic="session_summary"
        )

        self.assertEqual([entry.id for entry in entries], [mine])


if __name__ == "__main__":
    unittest.main()
