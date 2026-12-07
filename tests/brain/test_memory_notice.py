"""Tests for the notice stage's memory writer.

The model call is faked so these stay offline and never touch ``data/``.
"""

import tempfile
import unittest
from pathlib import Path

from brain.memory import Memory
from brain.system_one.notice import (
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


class ParseProposalTest(unittest.TestCase):
    def test_valid_object_is_normalized(self):
        proposal = parse_memory_proposal(
            '{"content": " User likes jazz. ", "topic": " music ", '
            '"keywords": ["jazz", " jazz ", ""]}'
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

    def test_string_keywords_are_split(self):
        proposal = parse_memory_proposal(
            '{"content": "A note", "keywords": "jazz music"}'
        )
        self.assertEqual(proposal["keywords"], ("jazz", "music"))

    def test_known_without_content_abstains(self):
        # The user only repeats something already stored: no write.
        self.assertIsNone(
            parse_memory_proposal('{"decision": "known", "content": null}')
        )

    def test_known_with_content_is_a_correction(self):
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
                dialogue={"User": "I play jazz", "Ani": "Nice"},
            )
        )
        self.assertIn("Scene: Ani talking with the user", prompt)
        self.assertIn("User: I play jazz\nAni: Nice", prompt)


class MemoryStateUpdateTest(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.memory = Memory(Path(self._tmp.name) / "memory.sqlite3")

    def tearDown(self) -> None:
        self.memory.close()
        self._tmp.cleanup()

    def test_update_writes_one_entry(self):
        fake = _FakeChat(
            '{"content": "User plays jazz on weekends.", '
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
        self.assertEqual(entry.topic, "music")
        self.assertEqual(entry.keywords, ("jazz", "weekend"))
        self.assertEqual(entry.with_whom, "subj_user")
        self.assertEqual(fake.calls[0]["format"], "json")

    def test_abstaining_model_writes_nothing(self):
        state = MemoryState(self.memory, chat_fn=_FakeChat('{"content": null}'))

        state.update(Context(scene="scene", dialogue={"User": "hi"}))

        self.assertEqual(self.memory.recall("hi"), [])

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

    def test_known_correction_is_written(self):
        fake = _FakeChat('{"decision": "known", "content": "User lives in Munich."}')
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
