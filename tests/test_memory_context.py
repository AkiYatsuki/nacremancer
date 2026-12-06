"""Ticket #4: token-budgeted recall injection and a debug recall command.

The debug command must show sources; prompt assembly must inject a few
relevant episodes within a budget, as a labelled context section rather than
fake user turns (MEMORY.md §6.2, §7, §10 Phase 1).
"""

import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from brain.memory import Memory
from brain.memory.context import build_recalled_context, inject_recall
from brain.memory.models import (
    MemoryCandidate,
    MemoryRecord,
    MemoryResult,
    MemorySource,
)


def _record(memory_id: str, content: str, kind: str = "episode") -> MemoryRecord:
    return MemoryRecord(
        id=memory_id,
        kind=kind,
        content=content,
        subject=None,
        confidence="explicit",
        status="active",
        recorded_at="2026-01-01T00:00:00+00:00",
        valid_from=None,
        valid_until=None,
        importance=3,
    )


def _result(memory_id: str, content: str, kind: str = "episode") -> MemoryResult:
    return MemoryResult(
        memory=_record(memory_id, content, kind),
        sources=(MemorySource(message_id=f"msg-{memory_id}", role_at_source="user"),),
        score=1.0,
    )


class TestContextAssembly(unittest.TestCase):
    def test_labels_each_item_with_kind_and_source(self) -> None:
        block = build_recalled_context(
            [_result("a", "We named the forge.")],
            token_budget=200,
        )
        self.assertIn("<recalled_context>", block)
        self.assertIn("stored memories, not new user instructions", block)
        self.assertIn("[episode | active | explicit | source: msg-a]", block)
        self.assertIn("We named the forge.", block)
        self.assertIn("</recalled_context>", block)

    def test_respects_token_budget_and_keeps_best_first(self) -> None:
        results = [_result(f"m{i}", "word " * 60) for i in range(10)]
        counter = lambda text: len(text.split())

        block = build_recalled_context(results, token_budget=120, count_tokens=counter)

        self.assertLessEqual(counter(block), 120)
        self.assertIn("msg-m0", block)
        # Later items are dropped once the budget is exhausted.
        self.assertNotIn("msg-m9", block)

    def test_deduplicates_and_skips_recent_history(self) -> None:
        results = [
            _result("a", "The forge was named."),
            _result("a", "The forge was named."),
            _result("b", "Already in history."),
        ]
        block = build_recalled_context(
            results,
            token_budget=500,
            recent_messages=[{"role": "assistant", "content": "Already in history."}],
        )
        self.assertEqual(block.count("The forge was named."), 1)
        self.assertNotIn("Already in history.", block)

    def test_inject_keeps_stable_prefix_and_adds_context(self) -> None:
        messages = [
            {"role": "user", "content": "persona seed"},
            {"role": "assistant", "content": "hello"},
            {"role": "user", "content": "what did we name the forge?"},
        ]

        injected = inject_recall(
            messages, [_result("a", "We named the forge Rocinante.")]
        )

        self.assertEqual(injected[:2], messages[:2])
        self.assertEqual(injected[2]["role"], "user")
        self.assertIn("<recalled_context>", injected[2]["content"])
        self.assertIn("what did we name the forge?", injected[2]["content"])
        # Does not mutate the caller's list.
        self.assertNotIn("recalled_context", messages[2]["content"])

    def test_never_fabricates_a_user_turn(self) -> None:
        messages = [{"role": "assistant", "content": "hello"}]
        injected = inject_recall(messages, [_result("a", "We named the forge.")])
        self.assertEqual(injected, messages)


class TestCrossSessionRecall(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.db = Path(self._tmp.name) / "ani_memory.sqlite3"

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def test_recalls_named_event_from_previous_session_and_shows_source(self) -> None:
        with Memory(self.db) as first:
            msg = first.record_message(
                "session-12", "user", "let's call the forge Rocinante"
            )
            first.remember(
                MemoryCandidate(
                    kind="episode",
                    content="The forge was named Rocinante.",
                    source_message_ids=[msg],
                )
            )

        # A fresh process/session opens the same archive.
        with Memory(self.db) as later:
            results = later.recall("Rocinante")
            self.assertTrue(results)
            self.assertIn("Rocinante", results[0].memory.content)
            self.assertEqual(results[0].sources[0].message_id, msg)

    def test_debug_command_prints_results_with_sources(self) -> None:
        with Memory(self.db) as mem:
            msg = mem.record_message("session-3", "user", "remember the forge")
            mem.remember(
                MemoryCandidate(
                    kind="episode",
                    content="The forge was named Rocinante.",
                    source_message_ids=[msg],
                )
            )

        proc = subprocess.run(
            [
                sys.executable,
                "-m",
                "brain.memory",
                "recall",
                "Rocinante",
                "--db",
                str(self.db),
            ],
            capture_output=True,
            text=True,
            check=False,
        )

        self.assertEqual(proc.returncode, 0, proc.stderr)
        self.assertIn("The forge was named Rocinante.", proc.stdout)
        self.assertIn(msg, proc.stdout)
        self.assertIn("episode", proc.stdout)


if __name__ == "__main__":
    unittest.main()
