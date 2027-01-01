"""Tests for the notice stage's memory writer.

The model call is faked so these stay offline and never touch ``data/``.
"""

import tempfile
import unittest
from pathlib import Path

from nacremancer.memory import Memory
from nacremancer.system_one.notice import (
    Context,
    MemoryState,
    build_memory_prompt,
    parse_memory_proposal,
)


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


class _SequenceChat:
    def __init__(self, *contents: str) -> None:
        self._contents = list(contents)
        self.calls: list[dict] = []

    def __call__(self, **kwargs) -> _Response:
        self.calls.append(kwargs)
        return _Response(self._contents.pop(0))


class ParseProposalTest(unittest.TestCase):
    def test_valid_object_is_normalized(self):
        proposal = parse_memory_proposal(
            '{"decision": "new", "content": " User likes jazz. ", '
            '"topic": " music ", "keywords": ["jazz", " jazz ", ""]}'
        )
        self.assertEqual(
            proposal,
            {
                "content": "User likes jazz.",
                "topic": "music",
                "keywords": ("jazz",),
                "decision": "new",
            },
        )

    def test_null_content_abstains(self):
        self.assertIsNone(parse_memory_proposal('{"content": null}'))
        self.assertIsNone(parse_memory_proposal('{"content": "   "}'))

    def test_invalid_json_returns_none(self):
        self.assertIsNone(parse_memory_proposal("not json"))
        self.assertIsNone(parse_memory_proposal("[1, 2, 3]"))

    def test_invalid_topic_becomes_none(self):
        proposal = parse_memory_proposal(
            '{"decision": "new", "content": "A note", "topic": 123}'
        )
        self.assertIsNone(proposal["topic"])

    def test_string_keywords_are_split(self):
        proposal = parse_memory_proposal(
            '{"decision": "new", "content": "A note", "keywords": "jazz music"}'
        )
        self.assertEqual(proposal["keywords"], ("jazz", "music"))

    def test_missing_decision_is_rejected(self):
        self.assertIsNone(parse_memory_proposal('{"content": "A note"}'))

    def test_unknown_decision_is_rejected(self):
        self.assertIsNone(
            parse_memory_proposal('{"decision": "maybe", "content": "A note"}')
        )

    def test_abstain_returns_none(self):
        self.assertIsNone(
            parse_memory_proposal('{"decision": "abstain", "content": "A note"}')
        )

    def test_known_without_content_abstains(self):
        # The user only repeats something already stored: no write.
        self.assertIsNone(
            parse_memory_proposal('{"decision": "known", "content": null}')
        )

    def test_known_with_content_is_normalized(self):
        proposal = parse_memory_proposal(
            '{"decision": "known", "content": "User lives in Munich."}'
        )
        self.assertEqual(proposal["decision"], "known")
        self.assertEqual(proposal["content"], "User lives in Munich.")


class BuildPromptTest(unittest.TestCase):
    def test_renders_scene_and_dialogue(self):
        prompt = build_memory_prompt(
            Context(
                scene="Ani talking with the user",
                dialogue={"User": "I play jazz", "Nova": "Nice"},
            )
        )
        self.assertIn("Scene: Ani talking with the user", prompt)
        self.assertIn("User: I play jazz\nNova: Nice", prompt)

    def test_contains_entity_attribution_rule(self):
        prompt = build_memory_prompt(
            Context(
                scene="Ani talking with the user",
                dialogue={"User": "She's allergic to peanuts"},
            )
        )
        self.assertIn("Self-contained Facts and Entity Attribution", prompt)
        self.assertIn(
            "resolve them using HISTORY if there is a clear antecedent", prompt
        )
        self.assertIn("Do not assume that the subject is User merely because", prompt)
        self.assertIn("If the referent is ambiguous, do not guess or assign", prompt)

    def test_instructs_topic_with_emoji(self):
        prompt = build_memory_prompt(
            Context(scene="s", dialogue={"User": "I play jazz"})
        )
        self.assertIn("prefixed with one fitting", prompt)
        self.assertIn("🎸 music", prompt)

    def test_lists_existing_topic_candidates(self):
        prompt = build_memory_prompt(
            Context(scene="s", dialogue={"User": "I play jazz"}),
            topics=["🎸 Music", "🏠 family"],
        )
        self.assertIn("Existing topics", prompt)
        self.assertIn("🎸 Music", prompt)
        self.assertIn("🏠 family", prompt)


class MemoryTopicAssignmentTest(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.memory = Memory(Path(self._tmp.name) / "memory.sqlite3")

    def tearDown(self) -> None:
        self.memory.close()
        self._tmp.cleanup()

    def _update(self, response: str, *, dialogue: str = "I play jazz."):
        fake = _FakeChat(response)
        state = MemoryState(self.memory, chat_fn=fake)
        state.update(Context(scene="scene", dialogue={"User": dialogue}))
        return fake

    def test_reuses_existing_topic_selected_by_model(self):
        self.memory.remember("User owns a guitar.", topic="🎸 Music")
        fake = self._update(
            '{"decision": "new", "content": "User plays jazz.", "topic": "🎸 Music"}'
        )

        entry = self.memory.recall("jazz")[0]
        self.assertEqual(entry.topic.display, "🎸 Music")
        self.assertEqual(entry.topic.name, "Music")
        self.assertEqual(entry.topic.emoji, "🎸")
        self.assertEqual(len(fake.calls), 1)

    def test_creates_new_topic_when_no_candidate_fits(self):
        self.memory.remember("User owns a guitar.", topic="🎸 Music")
        self._update(
            '{"decision": "new", "content": "User writes Python.", '
            '"topic": "🐍 python"}'
        )

        entry = self.memory.recall("python")[0]
        self.assertEqual(entry.topic.display, "🐍 python")
        self.assertEqual(entry.topic.name, "python")
        self.assertEqual(entry.topic.emoji, "🐍")

    def test_emoji_variation_reuses_existing_stored_topic(self):
        self.memory.remember("User owns a guitar.", topic="🎸 Music")
        self._update(
            '{"decision": "new", "content": "User plays jazz.", "topic": "🎵 music"}'
        )

        entry = self.memory.recall("jazz")[0]
        self.assertEqual(entry.topic.display, "🎸 Music")
        self.assertEqual(entry.topic.emoji, "🎸")
        topics = self.memory.list_topics()
        self.assertEqual([topic.display for topic in topics], ["🎸 Music"])

    def test_similar_topic_candidate_can_be_selected_by_llm(self):
        self.memory.remember("User owns a guitar.", topic="🎸 Music")
        existing = self.memory.list_topics()[0]
        fake = _SequenceChat(
            '{"decision": "new", "content": "User plays jazz.", '
            '"topic": "musical hobbies"}',
            '{"matched_topic_id": "' + existing.id + '"}',
        )
        state = MemoryState(self.memory, chat_fn=fake)

        state.update(Context(scene="scene", dialogue={"User": "I play jazz."}))

        entry = self.memory.recall("jazz")[0]
        self.assertEqual(entry.topic_id, existing.id)
        self.assertEqual(entry.topic.display, "🎸 Music")
        self.assertEqual(len(fake.calls), 2)
        self.assertIn("musical hobbies", fake.calls[1]["messages"][0]["content"])
        self.assertIn(existing.id, fake.calls[1]["messages"][0]["content"])

    def test_similar_topic_candidate_can_be_rejected_for_new_topic(self):
        self.memory.remember("User owns a guitar.", topic="🎸 Music")
        fake = _SequenceChat(
            '{"decision": "new", "content": "User plays jazz.", '
            '"topic": "musical hobbies"}',
            '{"matched_topic_id": null}',
        )
        state = MemoryState(self.memory, chat_fn=fake)

        state.update(Context(scene="scene", dialogue={"User": "I play jazz."}))

        entry = self.memory.recall("jazz")[0]
        self.assertEqual(entry.topic.display, "musical hobbies")

    def test_missing_or_invalid_topic_is_safe(self):
        self._update('{"decision": "new", "content": "User plays jazz."}')
        entry = self.memory.recall("jazz")[0]
        self.assertIsNone(entry.topic)
        self.assertIsNone(entry.topic_id)

        self._update(
            '{"decision": "new", "content": "User writes Python.", "topic": 42}',
            dialogue="I write Python.",
        )
        entry = self.memory.recall("python")[0]
        self.assertIsNone(entry.topic)
        self.assertIsNone(entry.topic_id)


class MemoryStateUpdateTest(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.memory = Memory(Path(self._tmp.name) / "memory.sqlite3")

    def tearDown(self) -> None:
        self.memory.close()
        self._tmp.cleanup()

    def test_update_writes_one_entry(self):
        fake = _FakeChat(
            '{"decision": "new", "content": "User plays jazz on weekends.", '
            '"topic": "music", "keywords": ["jazz", "weekend"]}'
        )
        state = MemoryState(self.memory, chat_fn=fake)

        state.update(
            Context(
                scene="Ani talking with the user",
                dialogue={"User": "I play jazz on weekends."},
                with_whom="subj_user",
            )
        )

        entry = self.memory.recall("jazz")[0]
        self.assertEqual(entry.content, "User plays jazz on weekends.")
        self.assertEqual(entry.topic.display, "music")
        self.assertEqual(entry.keywords, ("jazz", "weekend"))
        self.assertEqual(entry.with_whom, "subj_user")
        self.assertEqual(fake.calls[0]["format"], "json")

    def test_abstaining_model_writes_nothing(self):
        state = MemoryState(
            self.memory, chat_fn=_FakeChat('{"decision": "abstain", "content": null}')
        )

        state.update(Context(scene="scene", dialogue={"User": "hi"}))

        self.assertEqual(self.memory.recall("hi"), [])

    def test_abstain_with_content_still_writes_nothing(self):
        fake = _FakeChat('{"decision": "abstain", "content": "User likes tea."}')
        state = MemoryState(self.memory, chat_fn=fake)

        state.update(Context(scene="scene", dialogue={"User": "I like tea"}))

        self.assertEqual(self.memory.recall("tea"), [])

    def test_model_failure_is_swallowed(self):
        def boom(**kwargs):
            raise RuntimeError("model down")

        state = MemoryState(self.memory, chat_fn=boom)

        state.update(Context(scene="scene", dialogue={"User": "hi"}))

        self.assertEqual(self.memory.recall("hi"), [])


class RecallDedupTest(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.memory = Memory(Path(self._tmp.name) / "memory.sqlite3")
        self.memory.remember("User's name is Yuki.", with_whom="subj_user")

    def tearDown(self) -> None:
        self.memory.close()
        self._tmp.cleanup()

    def test_recall_is_passed_to_prompt(self):
        fake = _FakeChat('{"decision": "known", "content": null}')
        state = MemoryState(self.memory, chat_fn=fake)

        state.update(
            Context(
                scene="scene",
                history=[{"role": "user", "content": "it's Yuki, by the way"}],
                with_whom="subj_user",
            )
        )

        prompt = fake.calls[0]["messages"][0]["content"]
        self.assertIn("User's name is Yuki.", prompt)
        # decision=known means the repeat is skipped.
        self.assertEqual(
            len(self.memory.recall("", with_whom="subj_user", limit=10)), 1
        )

    def test_contradict_writes_new_fact(self):
        fake = _FakeChat(
            '{"decision": "contradict", "content": "User lives in Munich."}'
        )
        state = MemoryState(self.memory, chat_fn=fake)

        state.update(
            Context(
                scene="scene",
                history=[{"role": "user", "content": "I moved to Munich"}],
                with_whom="subj_user",
            )
        )

        contents = [
            e.content for e in self.memory.recall("", with_whom="subj_user", limit=10)
        ]
        self.assertIn("User lives in Munich.", contents)

    def test_known_echo_is_skipped(self):
        fake = _FakeChat('{"decision": "known", "content": "User\'s name is Yuki."}')
        state = MemoryState(self.memory, chat_fn=fake)

        state.update(
            Context(
                scene="scene",
                dialogue={"User": "my name is Yuki"},
                with_whom="subj_user",
            )
        )

        self.assertEqual(
            len(self.memory.recall("", with_whom="subj_user", limit=10)), 1
        )

    def test_new_with_identical_content_is_skipped(self):
        fake = _FakeChat('{"decision": "new", "content": "User\'s name is Yuki."}')
        state = MemoryState(self.memory, chat_fn=fake)

        state.update(
            Context(
                scene="scene",
                dialogue={"User": "my name is Yuki"},
                with_whom="subj_user",
            )
        )

        self.assertEqual(
            len(self.memory.recall("", with_whom="subj_user", limit=10)), 1
        )

    def test_contradict_does_not_overwrite_old_memory(self):
        self.memory.remember("User's favorite color is blue.", with_whom="subj_user")
        fake = _FakeChat(
            '{"decision": "contradict", "content": "User\'s favorite color is red."}'
        )
        state = MemoryState(self.memory, chat_fn=fake)

        state.update(
            Context(
                scene="scene",
                dialogue={"User": "my favorite color is red actually"},
                with_whom="subj_user",
            )
        )

        contents = [
            e.content for e in self.memory.recall("", with_whom="subj_user", limit=10)
        ]
        self.assertIn("User's favorite color is blue.", contents)
        self.assertIn("User's favorite color is red.", contents)

    def test_unknown_decision_writes_nothing(self):
        fake = _FakeChat('{"decision": "unknown", "content": "User likes tea."}')
        state = MemoryState(self.memory, chat_fn=fake)

        state.update(
            Context(
                scene="scene",
                dialogue={"User": "I like tea"},
                with_whom="subj_user",
            )
        )

        self.assertEqual(self.memory.recall("tea"), [])

    def test_without_recall_a_repeat_is_appended(self):
        fake = _FakeChat('{"decision": "new", "content": "User is named Yuki."}')
        state = MemoryState(self.memory, chat_fn=fake, use_recall=False)

        state.update(
            Context(
                scene="scene",
                dialogue={"User": "my name is Yuki"},
                with_whom="subj_user",
            )
        )

        prompt = fake.calls[0]["messages"][0]["content"]
        self.assertNotIn("Already remembered", prompt)
        self.assertEqual(
            len(self.memory.recall("", with_whom="subj_user", limit=10)), 2
        )


if __name__ == "__main__":
    unittest.main()
