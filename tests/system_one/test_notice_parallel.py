"""Tests for concurrent notice lanes and worker-built contexts.

The notice stage runs memory / session / relationship as independent lanes in
the background worker. These tests pin that the lanes actually overlap (so the
parallel path is wired) and that ``Context.from_turns`` builds the same dialogue
shape the worker relies on. No model calls, no stores, no ``data/``.
"""

import threading
import unittest

from nacremancer.system_one.notice import Context, notice


class _BarrierState:
    """A self-gating state that only finishes if its sibling runs at the same time."""

    self_gating = True

    def __init__(self, name, barrier):
        self.name = name
        self._barrier = barrier
        self.updated = False

    def update(self, context: Context) -> None:
        # Raises BrokenBarrierError (-> test failure) if the lanes are serial.
        self._barrier.wait()
        self.updated = True


class ParallelNoticeTest(unittest.TestCase):
    def test_self_gating_lanes_run_concurrently(self):
        barrier = threading.Barrier(2, timeout=2)
        a = _BarrierState("a", barrier)
        b = _BarrierState("b", barrier)

        notice(
            Context(scene="s", dialogue={"User": "hi"}),
            states=[a, b],
            max_workers=2,
        )

        self.assertTrue(a.updated)
        self.assertTrue(b.updated)

    def test_sequential_mode_still_runs_every_state(self):
        calls = []

        class _State:
            self_gating = True

            def __init__(self, name):
                self.name = name

            def update(self, context):
                calls.append(self.name)

        notice(
            Context(scene="s", dialogue={"User": "hi"}),
            states=[_State("a"), _State("b")],
        )

        self.assertEqual(calls, ["a", "b"])

    def test_before_lane_runs_per_lane(self):
        yielded = []

        class _State:
            def __init__(self, name):
                self.name = name
                self.self_gating = True

            def update(self, context):
                pass

        notice(
            Context(scene="s", dialogue={"User": "hi"}),
            states=[_State("a"), _State("b")],
            before_lane=lambda: yielded.append(1),
        )

        self.assertEqual(yielded, [1, 1])


class FromTurnsTest(unittest.TestCase):
    def test_from_turns_builds_dialogue_and_history(self):
        history = (
            {"role": "user", "content": "older"},
            {"role": "assistant", "content": "reply"},
            {"role": "user", "content": "latest"},
        )

        context = Context.from_turns(
            history,
            scene="A cafe",
            with_whom="subj_user",
            previous={"relationship": "still strangers"},
        )

        self.assertEqual(
            context.render_dialogue(), "User: older\nNova: reply\nUser: latest"
        )
        self.assertEqual(context.history, history)
        self.assertEqual(context.with_whom, "subj_user")
        self.assertEqual(context.previous, {"relationship": "still strangers"})
        self.assertEqual(context.latest_user_text(), "latest")

    def test_from_turns_copies_previous(self):
        previous = {"relationship": "x"}
        context = Context.from_turns([], scene="s", previous=previous)
        previous["relationship"] = "mutated"
        self.assertEqual(context.previous, {"relationship": "x"})


if __name__ == "__main__":
    unittest.main()
