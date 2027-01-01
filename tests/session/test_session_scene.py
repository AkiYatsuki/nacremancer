"""Behavioral tests for Session.scene().

SceneContext is the objective snapshot session hands to System One's
``feel.analyze``. It is not the LLM conversation window.
"""

import unittest
from datetime import datetime

from nacremancer.session.scene import SceneContext
from nacremancer.session.session import Session

DAY = datetime(2026, 12, 6, 21, 30)


class TestScene(unittest.TestCase):
    def test_scene_is_scenecontext(self):
        s = Session("seed", clock=lambda: DAY)
        self.assertIsInstance(s.scene(), SceneContext)

    def test_description_is_the_given_scene(self):
        s = Session("seed", scene_description="late night at home", clock=lambda: DAY)
        self.assertEqual(s.scene().description, "late night at home")

    def test_who_is_the_given_subject(self):
        s = Session("seed", who="subj_user", clock=lambda: DAY)
        self.assertEqual(s.scene().who, "subj_user")

    def test_who_defaults_to_none(self):
        s = Session("seed", clock=lambda: DAY)
        self.assertIsNone(s.scene().who)

    def test_context_is_objective_time_and_turn_count(self):
        s = Session("seed", clock=lambda: DAY)
        # A greeted session always has an opening assistant turn before the
        # first real user input.
        s.add_assistant("hi")
        s.add_user("hello")
        s.add_assistant("hey")
        s.add_user("how are you")
        s.add_assistant("good")
        ctx = s.scene().context
        self.assertEqual(ctx["time"], DAY.isoformat())
        # turns counts real user inputs; the seed does not count.
        self.assertEqual(ctx["turns"], 2)


if __name__ == "__main__":
    unittest.main()
