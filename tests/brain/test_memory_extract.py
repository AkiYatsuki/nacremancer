"""Session-boundary extraction: episodes reachable from a real session (§5.2).

This closes the runtime gap behind #4/#7: ``remember`` is now called from a
session boundary, so recall is non-empty across real sessions.
"""

import sqlite3
import tempfile
import unittest
from pathlib import Path

from brain.memory import Memory
from brain.memory.extract import min_episode_chars, propose_episodes


class TestExtraction(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.db = Path(self._tmp.name) / "ani_memory.sqlite3"
        self.mem = Memory(self.db)

    def tearDown(self) -> None:
        self.mem.close()
        self._tmp.cleanup()

    def _record(self, session: str, role: str, text: str) -> str:
        return self.mem.record_message(session, role, text)

    def test_salience_gate_skips_short_and_assistant_turns(self) -> None:
        self._record("s1", "user", "hi")
        self._record("s1", "assistant", "a very long assistant-only reply " * 4)
        long_user = self._record(
            "s1", "user", "we traced the prefill delay to cache eviction"
        )

        candidates = propose_episodes(self.mem.get_messages("s1"))

        self.assertEqual(len(candidates), 1)
        self.assertIn(long_user, candidates[0].source_message_ids)

    def test_extract_creates_episode_with_message_provenance(self) -> None:
        user = self._record(
            "s1", "user", "we traced the prefill delay to cache eviction"
        )
        assistant = self._record("s1", "assistant", "that explains the warmup")

        created = self.mem.extract_session("s1")

        self.assertEqual(len(created), 1)
        episode = self.mem.get_memory(created[0])
        self.assertEqual(episode.kind, "episode")
        self.assertEqual(
            {source.message_id for source in self.mem.get_memory_sources(episode.id)},
            {user, assistant},
        )

    def test_extract_is_idempotent(self) -> None:
        self._record("s1", "user", "we traced the prefill delay to cache eviction")
        self._record("s1", "assistant", "that explains the warmup")

        first = self.mem.extract_session("s1")
        second = self.mem.extract_session("s1")

        self.assertEqual(len(first), 1)
        self.assertEqual(second, [])
        with sqlite3.connect(self.db) as conn:
            count = conn.execute(
                "SELECT COUNT(*) FROM memories WHERE kind = 'episode'"
            ).fetchone()[0]
        self.assertEqual(count, 1)

    def test_two_episodes_create_a_reflection_linking_both(self) -> None:
        self._record("s1", "user", "we traced the prefill delay to cache eviction")
        self._record("s1", "user", "we also named the forge Rocinante")
        self._record("s1", "assistant", "noted, both are settled")

        self.mem.extract_session("s1")

        with sqlite3.connect(self.db) as conn:
            rows = conn.execute(
                "SELECT id FROM memories WHERE kind = 'reflection'"
            ).fetchall()
        self.assertEqual(len(rows), 1)
        reflection_id = rows[0][0]
        linked = self.mem.get_memory_links(reflection_id)
        self.assertEqual(len(linked), 2)
        self.assertTrue(all(record.kind == "episode" for record in linked))

    # -- script-aware salience gate (#16) ---------------------------------

    def test_short_chinese_turn_becomes_episode(self) -> None:
        chinese = "我最近在做一个语音助手项目"  # 13 chars, ordinary Chinese sentence
        self._record("s1", "user", chinese)

        created = self.mem.extract_session("s1")

        self.assertEqual(len(created), 1)
        self.assertEqual(self.mem.get_memory(created[0]).content, chinese)

    def test_short_chinese_filler_is_still_gated(self) -> None:
        self._record("s1", "user", "嗯，好")

        self.assertEqual(self.mem.extract_session("s1"), [])

    def test_short_latin_turn_is_still_gated(self) -> None:
        self._record("s1", "user", "ok sounds good")

        self.assertEqual(self.mem.extract_session("s1"), [])

    def test_threshold_scales_by_script(self) -> None:
        self.assertEqual(min_episode_chars("ok sounds good"), 32)
        self.assertEqual(min_episode_chars("我最近在做一个语音助手项目"), 12)
        self.assertEqual(min_episode_chars(""), 32)
        self.assertEqual(min_episode_chars("好的", min_chars=8), 8)

    def test_chinese_episode_that_is_too_short_is_gated(self) -> None:
        self._record("s1", "user", "今天累")

        self.assertEqual(self.mem.extract_session("s1"), [])


if __name__ == "__main__":
    unittest.main()
