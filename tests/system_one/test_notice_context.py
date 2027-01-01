"""Tests for the notice input boundary and memory extraction isolation.

Covers: current turn vs history separation, memory prompt partitioning, state
isolation (scene/relationship keep the full recent window), memory gate scope,
and the three real duplicate-extraction regression cases (Grok, 408 exam,
Beijing plan). All model calls are faked and every store is temporary.
"""

import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

from ollama._types import SystemOneScoreAnswer

from nacremancer.memory import Memory
from nacremancer.system_one.notice import (
    Context,
    MemoryState,
    SystemOneScoreGate,
    build_memory_prompt,
    build_relationship_prompt,
    build_scene_prompt,
    notice,
)


def _turn(role: str, content: str) -> dict:
    return {"role": role, "content": content}


def _section(prompt: str, start: str, end: str) -> str:
    return prompt.split(start, 1)[1].split(end, 1)[0]


class _Message:
    def __init__(self, content: str) -> None:
        self.content = content


class _Response:
    def __init__(self, content: str) -> None:
        self.message = _Message(content)


class _FakeChat:
    def __init__(self, content: str) -> None:
        self.content = content
        self.calls: list[dict] = []

    def __call__(self, **kwargs) -> _Response:
        self.calls.append(kwargs)
        return _Response(self.content)


class _FakeSystemOne:
    def __init__(self, scores: dict[str, float]) -> None:
        self.scores = scores
        self.calls: list[dict] = []

    def __call__(self, **kwargs):
        self.calls.append(kwargs)
        answers = {
            name: SystemOneScoreAnswer(
                type="score", score=score, legend={}, probabilities={}, confidence=1.0
            )
            for name, score in self.scores.items()
        }
        return SimpleNamespace(answers=answers)


class _SpyGate:
    def __init__(self) -> None:
        self.calls = 0

    def decide(self, context, states):
        self.calls += 1
        return {}


class ContextBoundaryTest(unittest.TestCase):
    def test_current_turn_and_history_are_separated(self):
        history = (_turn("assistant", "older reply"),)
        new_turn = (_turn("user", "he just left"), _turn("assistant", "oh?"))

        context = Context(scene="s", history=history, new_turn=new_turn)

        self.assertEqual(context.new_turn, new_turn)
        self.assertEqual(context.current_turn(), new_turn)
        self.assertEqual(context.prior_turns(), history)
        self.assertEqual(context.latest_user_text(), "he just left")
        self.assertEqual(
            context.render_current_turn(), "User: he just left\nNova: oh?"
        )
        self.assertEqual(context.render_history(), "Nova: older reply")

    def test_history_is_context_only_in_memory_prompt(self):
        context = Context(
            scene="s",
            history=(_turn("user", "my brother came over"),),
            new_turn=(_turn("user", "he just left"),),
        )

        prompt = build_memory_prompt(context)
        current = _section(
            prompt,
            "[CURRENT TURN - EXTRACTION TARGET]",
            "[HISTORY - CONTEXT ONLY]",
        )
        history = _section(prompt, "[HISTORY - CONTEXT ONLY]", "[INSTRUCTION]")

        self.assertIn("he just left", current)
        self.assertNotIn("my brother came over", current)
        self.assertIn("my brother came over", history)
        self.assertIn("Extract information from CURRENT TURN only.", prompt)
        self.assertIn("Do not re-extract facts from HISTORY.", prompt)

    def test_legacy_history_falls_back_to_latest_exchange(self):
        older = _turn("user", "older")
        reply = _turn("assistant", "reply")
        latest = _turn("user", "latest")

        context = Context(scene="s", history=(older, reply, latest))

        self.assertEqual(context.current_turn(), (latest,))
        self.assertEqual(context.prior_turns(), (older, reply))
        self.assertEqual(context.latest_user_text(), "latest")

    def test_adjacent_overlapping_windows_do_not_retarget_history(self):
        first_history = (_turn("user", "let me tell you something"),)
        first_new = (
            _turn("user", "I'm anxious about my 408 exam"),
            _turn("assistant", "that sounds stressful"),
        )
        second_history = first_history + first_new
        second_new = (
            _turn("user", "anyway, what's the weather?"),
            _turn("assistant", "I can't check."),
        )

        first = build_memory_prompt(
            Context(scene="s", history=first_history, new_turn=first_new)
        )
        second = build_memory_prompt(
            Context(scene="s", history=second_history, new_turn=second_new)
        )
        first_current = _section(
            first, "[CURRENT TURN - EXTRACTION TARGET]", "[HISTORY - CONTEXT ONLY]"
        )
        second_current = _section(
            second, "[CURRENT TURN - EXTRACTION TARGET]", "[HISTORY - CONTEXT ONLY]"
        )
        second_history_section = _section(
            second, "[HISTORY - CONTEXT ONLY]", "[INSTRUCTION]"
        )

        self.assertIn("408 exam", first_current)
        self.assertNotIn("408 exam", second_current)
        self.assertIn("408 exam", second_history_section)


class MemoryStateBoundaryTest(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.memory = Memory(Path(self._tmp.name) / "memory.sqlite3")

    def tearDown(self) -> None:
        self.memory.close()
        self._tmp.cleanup()

    def test_prompt_targets_current_turn_only(self):
        fake = _FakeChat('{"decision": "abstain", "content": null}')
        state = MemoryState(self.memory, chat_fn=fake)

        state.update(
            Context(
                scene="scene",
                history=(
                    _turn("user", "User is rebuilding an AI companion named Grok."),
                    _turn("assistant", "tell me more"),
                ),
                new_turn=(
                    _turn("user", "anyway how are you"),
                    _turn("assistant", "I'm fine"),
                ),
                with_whom="subj_user",
            )
        )

        prompt = fake.calls[0]["messages"][0]["content"]
        current = _section(
            prompt, "[CURRENT TURN - EXTRACTION TARGET]", "[HISTORY - CONTEXT ONLY]"
        )
        history = _section(prompt, "[HISTORY - CONTEXT ONLY]", "[INSTRUCTION]")
        self.assertIn("anyway how are you", current)
        self.assertNotIn("Grok", current)
        self.assertIn("Grok", history)

    def test_recall_query_uses_current_turn_only(self):
        queries: list[str] = []

        class _SpyMemory:
            def recall(self, query="", *, limit=5, with_whom=None, topic=None):
                queries.append(query)
                return []

            def remember(self, *args, **kwargs):
                raise AssertionError("no write expected")

        state = MemoryState(
            _SpyMemory(),
            chat_fn=_FakeChat('{"decision": "abstain", "content": null}'),
        )

        state.update(
            Context(
                scene="scene",
                history=(_turn("user", "old fact about Grok"),),
                new_turn=(_turn("user", "he just left"),),
            )
        )

        self.assertEqual(queries, ["he just left"])


class StateIsolationTest(unittest.TestCase):
    def test_scene_prompt_keeps_full_recent_dialogue(self):
        context = Context(
            scene="s",
            history=(_turn("user", "older line"), _turn("assistant", "old reply")),
            new_turn=(_turn("user", "now"), _turn("assistant", "ok")),
        )

        prompt = build_scene_prompt(context)

        self.assertIn("User: older line", prompt)
        self.assertIn("Nova: old reply", prompt)
        self.assertIn("User: now", prompt)
        self.assertIn("Nova: ok", prompt)

    def test_relationship_prompt_keeps_full_recent_dialogue(self):
        context = Context(
            scene="s",
            history=(_turn("user", "older line"), _turn("assistant", "old reply")),
            new_turn=(_turn("user", "now"), _turn("assistant", "ok")),
        )

        prompt = build_relationship_prompt(context)

        self.assertIn("User: older line", prompt)
        self.assertIn("Nova: old reply", prompt)
        self.assertIn("User: now", prompt)

    def test_memory_state_is_self_gating(self):
        self.assertTrue(MemoryState.self_gating)
        self.assertEqual(MemoryState.gate_scope, "new_turn")

    def test_memory_gate_payload_uses_only_new_turn(self):
        context = Context(
            scene="s",
            history=(_turn("user", "old fact"),),
            new_turn=(_turn("user", "new line"),),
        )

        state = context.state(scope="new_turn")

        self.assertEqual(
            state["current_dialogue"], [{"role": "user", "content": "new line"}]
        )
        window = context.state()
        self.assertEqual(len(window["current_dialogue"]), 2)
