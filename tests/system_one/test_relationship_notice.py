"""Tests for the notice stage's relationship writer.

A temporary :class:`Relationship` store keeps these offline and fully isolated
from ``data/`` (see AGENTS.md); the model call is faked.
"""

import tempfile
import unittest
from pathlib import Path

from nacremancer.system_one.notice import (
    Context,
    RelationshipState,
    build_relationship_prompt,
    parse_relationship_proposal,
)
from nacremancer.relationship import Relationship, Subject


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


class ParseRelationshipProposalTest(unittest.TestCase):
    def test_json_object_is_parsed(self):
        self.assertEqual(
            parse_relationship_proposal('{"dimension_updates": {}}'),
            {"dimension_updates": {}},
        )

    def test_mapping_passes_through(self):
        proposal = {"dimension_updates": {"trust": {"value": 0.2}}}
        self.assertIs(parse_relationship_proposal(proposal), proposal)

    def test_invalid_json_returns_none(self):
        self.assertIsNone(parse_relationship_proposal("not json"))


class BuildRelationshipPromptTest(unittest.TestCase):
    def test_includes_scene_and_dialogue(self):
        prompt = build_relationship_prompt(
            Context(
                scene="A cafe with the user",
                dialogue={"User": "thanks for covering me"},
            )
        )
        self.assertIn("Scene: A cafe with the user", prompt)
        self.assertIn("User: thanks for covering me", prompt)

    def test_allows_assessments_but_not_unilateral_activation(self):
        prompt = build_relationship_prompt(Context(scene="scene"))
        self.assertIn("relationship_assessments", prompt)
        self.assertIn("behavioral_inference", prompt)
        self.assertIn("must NOT become active here", prompt)
        # The old prompt contradicted the supplied previous state.
        self.assertNotIn("all dimensions unknown; no assessments", prompt)


class RelationshipStateUpdateTest(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.relationship = Relationship(Path(self._tmp.name) / "persons")
        self.relationship.upsert_subject(Subject(id="subj_agent", kind="agent"))
        self.relationship.upsert_subject(Subject(id="subj_user", kind="human"))
        self.relationship.create_record("subj_agent", "subj_user")

    def tearDown(self) -> None:
        self.relationship.close()
        self._tmp.cleanup()

    def _state(self, content: str) -> RelationshipState:
        return RelationshipState(
            self.relationship,
            target_id="subj_user",
            owner_id="subj_agent",
            chat_fn=_FakeChat(content),
        )

    def test_update_commits_dimension_through_domain(self):
        fake = _FakeChat(
            '{"dimension_updates": {"trust": {"value": 0.2, "confidence": 0.6}}, '
            '"reason": "user kept a promise"}'
        )
        state = RelationshipState(
            self.relationship,
            target_id="subj_user",
            owner_id="subj_agent",
            chat_fn=fake,
        )

        state.update(
            Context(
                scene="Ani talking with the user",
                dialogue={"User": "I did what I promised."},
                with_whom="subj_user",
            )
        )

        record = self.relationship.get_record("subj_user", "subj_agent")
        self.assertEqual(record.subjective_state.trust, 0.2)
        self.assertEqual(fake.calls[0]["format"], "json")

    def test_update_activates_friend_assessment(self):
        fake = _FakeChat(
            '{"relationship_assessments": [{"type_id": "friend", '
            '"status": "active", "basis": "behavioral_inference", '
            '"confidence": 0.7}], "reason": "they act like friends"}'
        )
        state = RelationshipState(
            self.relationship,
            target_id="subj_user",
            owner_id="subj_agent",
            chat_fn=fake,
        )

        state.update(
            Context(
                scene="Ani talking with the user",
                dialogue={"User": "you're my friend"},
                with_whom="subj_user",
            )
        )

        record = self.relationship.get_record("subj_user", "subj_agent")
        friend = next((a for a in record.assessments if a.type_id == "friend"), None)
        self.assertIsNotNone(friend)
        self.assertEqual(friend.status, "active")

    def test_unilateral_romantic_activation_is_rejected(self):
        fake = _FakeChat(
            '{"relationship_assessments": [{"type_id": "romantic_partner", '
            '"status": "active", "basis": "feels close"}]}'
        )
        state = RelationshipState(
            self.relationship,
            target_id="subj_user",
            owner_id="subj_agent",
            chat_fn=fake,
        )

        state.update(Context(scene="scene", dialogue={"User": "i like you"}))

        record = self.relationship.get_record("subj_user", "subj_agent")
        self.assertEqual(record.assessments, [])

    def test_abstaining_model_writes_nothing(self):
        state = self._state("not json")

        state.update(Context(scene="scene", dialogue={"User": "hi"}))

        record = self.relationship.get_record("subj_user", "subj_agent")
        self.assertIsNone(record.subjective_state.trust)

    def test_model_failure_is_swallowed(self):
        def boom(**kwargs):
            raise RuntimeError("model down")

        state = RelationshipState(
            self.relationship,
            target_id="subj_user",
            owner_id="subj_agent",
            chat_fn=boom,
        )

        state.update(Context(scene="scene", dialogue={"User": "hi"}))

        record = self.relationship.get_record("subj_user", "subj_agent")
        self.assertIsNone(record.subjective_state.trust)


if __name__ == "__main__":
    unittest.main()
