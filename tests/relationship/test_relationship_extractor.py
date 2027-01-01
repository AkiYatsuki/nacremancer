"""Pure helpers of the model-facing relationship extractor.

The network call itself is exercised by ``scripts/eval/eval_relationship_proposal.py``;
these tests pin the deterministic pieces: JSON recovery, snippet shaping, and the
prompt's schema so it cannot silently drift from the domain dimensions.
"""

import unittest

from nacremancer.relationship_extractor import (
    build_extraction_prompt,
    conversation_snippet,
    extract_json,
)
from nacremancer.relationship.state import DIMENSION_RANGES


class ExtractJsonTest(unittest.TestCase):
    def test_plain_object(self):
        self.assertEqual(extract_json('{"a": 1}'), {"a": 1})

    def test_markdown_fence(self):
        self.assertEqual(extract_json('```json\n{"a": 1}\n```'), {"a": 1})

    def test_surrounding_prose(self):
        self.assertEqual(extract_json('sure: {"a": 1} done'), {"a": 1})

    def test_garbage_returns_none(self):
        self.assertIsNone(extract_json("no json here"))
        self.assertIsNone(extract_json('{"broken": }'))
        self.assertIsNone(extract_json("[1, 2, 3]"))


class ConversationSnippetTest(unittest.TestCase):
    def test_renders_roles(self):
        messages = [
            {"role": "user", "content": "hi"},
            {"role": "assistant", "content": "hey"},
        ]
        self.assertEqual(conversation_snippet(messages), "User: hi\nNova: hey")

    def test_skips_empty_and_unknown_roles(self):
        messages = [
            {"role": "user", "content": "  "},
            {"role": "system", "content": "ignored"},
            {"role": "assistant", "content": "hey"},
        ]
        self.assertEqual(conversation_snippet(messages), "Nova: hey")

    def test_keeps_only_the_tail(self):
        messages = [
            {"role": "user", "content": "u1"},
            {"role": "assistant", "content": "a1"},
            {"role": "user", "content": "u2"},
            {"role": "assistant", "content": "a2"},
            {"role": "user", "content": "u3"},
        ]
        # rounds=1 -> at most last 3 turns.
        self.assertEqual(
            conversation_snippet(messages, rounds=1), "User: u2\nNova: a2\nUser: u3"
        )


class ExtractionPromptTest(unittest.TestCase):
    def test_lists_every_dimension(self):
        prompt = build_extraction_prompt("User: hi")
        for name in DIMENSION_RANGES:
            self.assertIn(name, prompt)

    def test_forbids_attitude_without_evidence(self):
        prompt = build_extraction_prompt("User: hi")
        self.assertIn("Do NOT output other_attitude_estimate", prompt)
        self.assertIn("Conversation snippet:\nUser: hi", prompt)


if __name__ == "__main__":
    unittest.main()
