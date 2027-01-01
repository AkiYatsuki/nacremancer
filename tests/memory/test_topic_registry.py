"""Tests for the dedicated Topic registry and Node topic_id references."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from nacremancer.memory import (
    SQLite,
    assign_topic,
    create_association,
    get_or_create_topic,
    list_topics,
    remember_node,
)


class TopicRegistryTestCase(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.store = SQLite(Path(self._tmp.name) / "memory.sqlite3")

    def tearDown(self) -> None:
        self.store.close()
        self._tmp.cleanup()


class TestTopicRegistry(TopicRegistryTestCase):
    def test_create_with_emoji_stores_name_and_emoji_separately(self):
        topic = get_or_create_topic(self.store, "Music Production", "🎸")

        self.assertEqual(topic.name, "Music Production")
        self.assertEqual(topic.emoji, "🎸")
        self.assertEqual(topic.normalized, "music production")
        self.assertEqual(self.store.get_topic(topic.id), topic)

    def test_create_without_emoji_leaves_emoji_null(self):
        topic = get_or_create_topic(self.store, "Family")

        self.assertIsNone(topic.emoji)
        self.assertEqual(topic.name, "Family")
        self.assertEqual(self.store.get_topic(topic.id).emoji, None)

    def test_stable_ids_and_exact_normalized_uniqueness(self):
        first = get_or_create_topic(self.store, "Music Production", "🎸")
        again = get_or_create_topic(self.store, "  music   production ", "🎵")

        self.assertEqual(first.id, again.id)
        self.assertEqual(again.emoji, "🎸")
        self.assertEqual(len(list_topics(self.store)), 1)

    def test_new_topic_without_emoji_stays_null_on_reopen(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "memory.sqlite3"
            store = SQLite(path)
            try:
                topic = get_or_create_topic(store, "Family")
                self.assertIsNone(topic.emoji)
            finally:
                store.close()
            reopened = SQLite(path, read_only=True)
            try:
                self.assertIsNone(reopened.get_topic(topic.id).emoji)
            finally:
                reopened.close()

    def test_emoji_independent_matching_reuses_canonical_topic(self):
        existing = get_or_create_topic(self.store, "Music Production", "🎸")

        matched = assign_topic(self.store, "🎵 music production")

        self.assertIsNotNone(matched)
        self.assertEqual(matched.id, existing.id)
        self.assertEqual(matched.display, "🎸 Music Production")

    def test_invalid_llm_topic_id_is_rejected(self):
        get_or_create_topic(self.store, "Music Production", "🎸")

        def fake_chat(**kwargs):
            return type(
                "Response",
                (),
                {
                    "message": type(
                        "Message", (), {"content": '{"matched_topic_id": "bogus"}'}
                    )()
                },
            )()

        matched = assign_topic(
            self.store,
            "musical projects",
            chat_fn=fake_chat,
            model="test",
        )

        self.assertIsNotNone(matched)
        self.assertEqual(matched.name, "musical projects")


class TestNodeTopicReferences(TopicRegistryTestCase):
    def test_fact_and_association_share_topic_id(self):
        fact_id = remember_node(self.store, "User plays guitar.", topic="🎸 Music")
        association_id = create_association(
            self.store,
            content="User is musical.",
            source_ids=[fact_id],
            confidence=0.7,
            topic="🎵 music",
        )

        fact = self.store.get_node(fact_id)
        association = self.store.get_node(association_id)
        self.assertIsNotNone(fact.topic_id)
        self.assertEqual(fact.topic_id, association.topic_id)
        self.assertEqual(fact.topic.name, "Music")
        self.assertEqual(fact.topic.emoji, "🎸")

    def test_missing_topic_safely_results_in_null_reference(self):
        fact_id = remember_node(self.store, "User likes tea.")

        fact = self.store.get_node(fact_id)

        self.assertIsNone(fact.topic_id)
        self.assertIsNone(fact.topic)


if __name__ == "__main__":
    unittest.main()
