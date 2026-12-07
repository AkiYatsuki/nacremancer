"""Tests for the notice stage's session (scene) writer.

The model call is faked and the Session is in-memory, so these stay offline and
never touch ``data/``.
"""

import unittest

from brain.system_one.notice import (
    Context,
    SessionState,
    build_scene_prompt,
    parse_scene_proposal,
)
from session.session import Session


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


class ParseSceneProposalTest(unittest.TestCase):
    def test_scene_is_normalized(self):
        self.assertEqual(
            parse_scene_proposal('{"scene": "  A cafe, talking with the user. "}'),
            "A cafe, talking with the user.",
        )

    def test_description_key_is_accepted(self):
        self.assertEqual(
            parse_scene_proposal('{"description": "At home."}'), "At home."
        )

    def test_null_or_blank_abstains(self):
        self.assertIsNone(parse_scene_proposal('{"scene": null}'))
        self.assertIsNone(parse_scene_proposal('{"scene": "   "}'))

    def test_invalid_json_returns_none(self):
        self.assertIsNone(parse_scene_proposal("not json"))
        self.assertIsNone(parse_scene_proposal("[1, 2]"))


class BuildScenePromptTest(unittest.TestCase):
    def test_renders_current_scene_and_dialogue(self):
        prompt = build_scene_prompt(
            Context(
                scene="Ani talking with the user",
                dialogue={"User": "my friend just joined"},
            )
        )
        self.assertIn("Current scene: Ani talking with the user", prompt)
        self.assertIn("User: my friend just joined", prompt)


class SessionStateUpdateTest(unittest.TestCase):
    def test_update_writes_scene_through_session(self):
        session = Session("seed", scene_description="Ani alone at home.")
        fake = _FakeChat('{"scene": "Ani at a cafe with the user."}')
        state = SessionState(session, chat_fn=fake)

        state.update(
            Context(
                scene="Ani alone at home.",
                dialogue={"User": "let's go to a cafe"},
                with_whom="subj_user",
            )
        )

        self.assertEqual(session.scene().description, "Ani at a cafe with the user.")
        self.assertEqual(fake.calls[0]["format"], "json")

    def test_abstaining_model_leaves_scene_untouched(self):
        session = Session("seed", scene_description="Ani alone at home.")
        state = SessionState(session, chat_fn=_FakeChat('{"scene": null}'))

        state.update(Context(scene="Ani alone at home.", dialogue={"User": "hi"}))

        self.assertEqual(session.scene().description, "Ani alone at home.")

    def test_model_failure_is_swallowed(self):
        session = Session("seed", scene_description="Ani alone at home.")

        def boom(**kwargs):
            raise RuntimeError("model down")

        state = SessionState(session, chat_fn=boom)

        state.update(Context(scene="Ani alone at home.", dialogue={"User": "hi"}))

        self.assertEqual(session.scene().description, "Ani alone at home.")


if __name__ == "__main__":
    unittest.main()
