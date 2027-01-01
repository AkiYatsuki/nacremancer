"""Tests for the notice stage's session (scene) writer.

The model call is faked and the Session is in-memory, so these stay offline and
never touch ``data/``.
"""

import unittest

from nacremancer.system_one.notice import (
    Context,
    SessionState,
    SystemOneScoreGate,
    build_scene_prompt,
    notice,
    parse_scene_proposal,
)
from nacremancer.session.session import Session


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


class ContextRenderTest(unittest.TestCase):
    def test_history_wins_over_latest_exchange(self):
        context = Context(
            scene="s",
            dialogue={"User": "latest"},
            history=[
                {"role": "user", "content": "older"},
                {"role": "assistant", "content": "reply"},
                {"role": "user", "content": "latest"},
            ],
        )

        self.assertEqual(
            context.render_dialogue(), "User: older\nNova: reply\nUser: latest"
        )

    def test_state_carries_previous(self):
        context = Context(
            scene="s",
            dialogue={"User": "hi"},
            previous={"relationship": "still strangers"},
        )

        self.assertEqual(
            context.state()["context"], {"relationship": "still strangers"}
        )

    def test_scene_prompt_includes_previous_relationship(self):
        prompt = build_scene_prompt(
            Context(
                scene="A cafe",
                dialogue={"User": "hi"},
                previous={"scene": "A cafe", "relationship": "still strangers"},
            )
        )

        self.assertIn("Relationship: still strangers", prompt)
        # The scene line is not duplicated when it matches ``scene``.
        self.assertEqual(prompt.count("A cafe"), 1)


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

    def test_update_false_abstains_even_with_scene(self):
        self.assertIsNone(
            parse_scene_proposal('{"update": false, "scene": "At a cafe."}')
        )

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


class _StubState:
    def __init__(self, name: str, criteria=("c0", "c1"), threshold: float = 1.85):
        self.name = name
        self.criteria = criteria
        self.threshold = threshold
        self.updated = False

    def update(self, context) -> None:
        self.updated = True


class _FakeSystemOne:
    def __init__(self, scores: dict[str, float]) -> None:
        self.scores = scores
        self.calls: list[dict] = []

    def __call__(self, **kwargs):
        from types import SimpleNamespace

        from ollama._types import SystemOneScoreAnswer

        self.calls.append(kwargs)
        answers = {
            name: SystemOneScoreAnswer(
                type="score", score=score, legend={}, probabilities={}, confidence=1.0
            )
            for name, score in self.scores.items()
        }
        return SimpleNamespace(answers=answers)


class _FixedGate:
    def __init__(self, decisions: dict[str, bool]) -> None:
        self.decisions = decisions
        self.calls = 0

    def decide(self, context, states):
        self.calls += 1
        return self.decisions


class BatchingGateTest(unittest.TestCase):
    def test_all_states_share_one_systemone_call(self):
        fake = _FakeSystemOne({"a": 3.0, "b": 1.0})
        gate = SystemOneScoreGate(systemone_fn=fake)
        a, b = _StubState("a"), _StubState("b")

        decisions = gate.decide(Context(scene="s", dialogue={"User": "hi"}), [a, b])

        self.assertEqual(decisions, {"a": True, "b": False})
        self.assertEqual(len(fake.calls), 1)  # N states -> 1 call
        self.assertEqual(set(fake.calls[0]["questions"]), {"a", "b"})

    def test_notice_updates_only_selected_states_via_injected_gate(self):
        gate = _FixedGate({"a": True, "b": False})
        a, b = _StubState("a"), _StubState("b")

        notice(Context(scene="s", dialogue={"User": "hi"}), states=[a, b], gate=gate)

        self.assertTrue(a.updated)
        self.assertFalse(b.updated)
        self.assertEqual(gate.calls, 1)  # one batched decision for all states

    def test_self_gating_state_bypasses_the_batched_gate(self):
        class _SelfState(_StubState):
            self_gating = True

        gate = _FixedGate({})
        state = _SelfState("s")

        notice(Context(scene="s", dialogue={"User": "hi"}), states=[state], gate=gate)

        self.assertTrue(state.updated)  # runs unconditionally, decides itself
        self.assertEqual(gate.calls, 0)  # not sent through the score gate


class ThresholdWiringTest(unittest.TestCase):
    def test_session_uses_its_own_threshold(self):
        from nacremancer.system_one.notice import (
            MEMORY_SCORE_THRESHOLD,
            SESSION_SCORE_THRESHOLD,
            MemoryState,
            SessionState,
        )

        # Session was calibrated separately: reusing memory's threshold tanked
        # recall, so the two must not share a constant.
        self.assertEqual(SessionState.threshold, SESSION_SCORE_THRESHOLD)
        self.assertEqual(MemoryState.threshold, MEMORY_SCORE_THRESHOLD)
        self.assertNotEqual(SESSION_SCORE_THRESHOLD, MEMORY_SCORE_THRESHOLD)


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
