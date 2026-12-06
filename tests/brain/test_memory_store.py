"""Phase 0 archive acceptance: restart-safe, byte-for-byte round-trip.

Red first: ``brain.memory`` is not implemented yet, so importing this module
must fail. Green when the SQLite archive persists exact content across a
reopen and survives trimming the in-memory prompt history.
"""

import tempfile
import unittest
from pathlib import Path

from brain.memory import Memory
from brain.memory.models import MemoryCandidate
from session.session import Session

TRICKY = 'line1\nline2\t\ttabs  unicode: 你好 🎧 null-safe "quotes" \\back'


class TestArchiveRoundTrip(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.db = Path(self._tmp.name) / "ani_memory.sqlite3"

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def test_survives_restart_byte_for_byte(self):
        with Memory(self.db) as m:
            m.record_message("s1", "user", TRICKY)
            m.record_message("s1", "assistant", "reply ✓")

        # Simulate a restart: fresh Memory on the same file.
        with Memory(self.db) as m:
            msgs = m.get_messages("s1")

        self.assertEqual([r.role for r in msgs], ["user", "assistant"])
        self.assertEqual([r.sequence for r in msgs], [1, 2])
        self.assertEqual(msgs[0].content.encode(), TRICKY.encode())

    def test_sessions_isolated_and_ordered(self):
        with Memory(self.db) as m:
            m.record_message("a", "user", "u1")
            m.record_message("b", "user", "b1")
            m.record_message("a", "assistant", "a2")
            seqs = [(r.sequence, r.content) for r in m.get_messages("a")]
        self.assertEqual(seqs, [(1, "u1"), (2, "a2")])

    def test_invalid_role_rejected(self):
        with Memory(self.db) as m:
            with self.assertRaises(ValueError):
                m.record_message("s", "critic", "nope")

    def test_trimming_prompt_never_deletes_archive(self):
        with Memory(self.db) as m:
            s = Session("seed")
            for i in range(40):
                s.messages.append({"role": "user", "content": f"u{i}"})
                m.record_message("s", "user", f"u{i}")
                s.messages.append({"role": "assistant", "content": f"a{i}"})
                m.record_message("s", "assistant", f"a{i}")
                s.trim()
            self.assertLess(len(s.messages), 80)

        with Memory(self.db) as m:
            self.assertEqual(len(m.get_messages("s")), 80)

    def test_memory_sources_carry_session_id(self):
        with Memory(self.db) as m:
            msg = m.record_message("session-7", "user", "hello")
            memory_id = m.remember(
                MemoryCandidate(
                    kind="episode",
                    content="A greeting.",
                    source_message_ids=[msg],
                )
            )
            source = m.get_memory_sources(memory_id)[0]

        self.assertEqual(source.message_id, msg)
        self.assertEqual(source.session_id, "session-7")

    def test_backup_and_export(self):
        with Memory(self.db) as m:
            m.record_message("s", "user", "hello")
            dump = m.export()
            backup = Path(self._tmp.name) / "backup.sqlite3"
            m.backup(backup)

        self.assertEqual(dump["messages"][0]["content"], "hello")
        with Memory(backup) as m2:
            self.assertEqual(m2.get_messages("s")[0].content, "hello")


if __name__ == "__main__":
    unittest.main()
