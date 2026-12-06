"""Ticket #4/#12: token-budgeted recall as a dedicated prompt section.

The debug command must show sources; prompt assembly must inject a few
relevant episodes within a budget, as a labelled context section rather than
fake user turns or prepended user text (MEMORY.md §6.2, §7, §10 Phase 1).

Ticket #12: the recall section must live in a stable position that keeps the
persisted history a stable prefix of the prompt across *multiple* turns, so
Ollama's KV/prefix cache is reused and the user's turns are never rewritten.
"""

import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from brain.memory import Memory
from brain.memory.context import (
    build_recalled_context,
    estimate_tokens,
    inject_recall,
)
from brain.memory.models import (
    MemoryCandidate,
    MemoryRecord,
    MemoryResult,
    MemorySource,
)
from session.history import append_user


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

    def test_estimate_tokens_is_script_aware(self) -> None:
        cjk = "熔炉在黎明时分" * 10
        ascii_text = "a" * len(cjk)
        # CJK costs roughly one token per character; ASCII ~4 chars/token.
        self.assertGreater(estimate_tokens(cjk), estimate_tokens(ascii_text) * 3)

    def test_cjk_over_budget_is_trimmed(self) -> None:
        cjk = "熔" * 200  # 200 CJK chars
        # chars/4 (~50) would wrongly admit this under a 100-token budget;
        # the calibrated, script-aware estimate (~208) must trim it.
        self.assertGreater(estimate_tokens(cjk), 100)
        block = build_recalled_context([_result("c", cjk)], token_budget=100)
        self.assertEqual(block, "")

    def test_ascii_within_budget_is_admitted(self) -> None:
        ascii_text = "word " * 20  # 100 chars ~ 25 tokens
        block = build_recalled_context([_result("a", ascii_text)], token_budget=100)
        self.assertIn("word", block)

    def test_inject_keeps_stable_prefix_and_adds_context(self) -> None:
        messages = [
            {"role": "user", "content": "persona seed"},
            {"role": "assistant", "content": "hello"},
            {"role": "user", "content": "what did we name the forge?"},
        ]

        injected = inject_recall(
            messages, [_result("a", "We named the forge Rocinante.")]
        )

        # The persona seed and the real user turn are byte-for-byte untouched:
        # recall is never prepended to user text (§7, ticket #12).
        self.assertEqual(injected[0], messages[0])
        self.assertEqual(injected[2], messages[2])

        # The dedicated section rides the assistant turn, just before the user.
        self.assertEqual(injected[1]["role"], "assistant")
        self.assertIn("<recalled_context>", injected[1]["content"])
        self.assertIn("We named the forge Rocinante.", injected[1]["content"])
        for message in injected:
            if message["role"] == "user":
                self.assertNotIn("recalled_context", message["content"])

        # Role alternation is preserved and the prompt still ends on user.
        self.assertEqual([m["role"] for m in injected], ["user", "assistant", "user"])

        # Does not mutate the caller's list.
        self.assertNotIn("recalled_context", messages[1]["content"])

    def test_prompt_prefix_is_stable_across_turns(self) -> None:
        # Persona seed (user[0]) + opening assistant reply, as chat.py builds it.
        messages = [
            {"role": "user", "content": "persona seed"},
            {"role": "assistant", "content": "opening reply"},
        ]
        turns = [
            ("what should we name the forge?", "m1", "The forge was named Rocinante."),
            ("do you remember the old name?", "m2", "Rocinante was chosen at dawn."),
            ("tell me about it.", "m3", "Its bell rang once at dusk."),
        ]

        prompts: list[list[dict]] = []
        snapshots: list[list[dict]] = []

        for turn, (user_text, memory_id, content) in enumerate(turns):
            append_user(messages, user_text)
            # Persisted history at the moment we assemble the prompt.
            snapshots.append([dict(m) for m in messages])

            prompt = inject_recall(messages, [_result(memory_id, content)])
            prompts.append(prompt)

            # Only the assistant turn right before the current user is extended;
            # every other message equals the persisted one exactly.
            carrier = len(messages) - 2
            self.assertEqual(messages[carrier]["role"], "assistant")
            for index, (sent, persisted) in enumerate(zip(prompt, messages)):
                if index == carrier:
                    self.assertEqual(sent["role"], "assistant")
                    self.assertTrue(sent["content"].startswith(persisted["content"]))
                    self.assertIn("<recalled_context>", sent["content"])
                else:
                    self.assertEqual(sent, persisted)

            # The stable prefix (everything before the recall section) is exactly
            # the persisted history — user content is never rewritten.
            stable_prefix = prompt[:carrier] + [
                {"role": "assistant", "content": messages[carrier]["content"]}
            ]
            self.assertEqual(stable_prefix, messages[: carrier + 1])
            for message in messages:
                if message["role"] == "user":
                    self.assertNotIn("recalled_context", message["content"])

            # Simulate the model reply being persisted for the next turn.
            messages.append({"role": "assistant", "content": f"reply {turn}"})

        # Persisted history is append-only between turns (no in-place rewrite).
        for earlier, later in zip(snapshots, snapshots[1:]):
            self.assertEqual(later[: len(earlier)], earlier)

        # So the prefix up to the recall section is identical across turns:
        # turn N's stable prefix is a prefix of the prompt sent on turn N+1.
        for prev_snapshot, next_prompt in zip(snapshots, prompts[1:]):
            self.assertEqual(next_prompt[: len(prev_snapshot)], prev_snapshot)

        # And every prompt keeps a valid user/assistant alternation.
        for prompt in prompts:
            roles = [m["role"] for m in prompt]
            self.assertEqual(roles[0], "user")
            self.assertEqual(roles[-1], "user")
            for i in range(1, len(roles)):
                self.assertNotEqual(roles[i - 1], roles[i])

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

    def test_recall_label_uses_session_and_message_ids(self) -> None:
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

        with Memory(self.db) as later:
            block = build_recalled_context(later.recall("Rocinante"))

        # Sources are labelled ``session-id/msg-message-id`` (§7).
        self.assertIn(f"source: session-12/msg-{msg}", block)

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
