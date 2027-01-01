"""Serialization contract for Session.scene() -> System One request.

Characterization test: pins the real path that ``feel.analyze`` relies on,

    Session.scene() -> SystemOneRequest -> model_dump(exclude_none=True) -> JSON

The risk this guards against lives in the *JSON* step, not ``model_dump`` (an
un-serializable value survives ``model_dump`` and only fails at ``json.dumps``).
So the assertion runs the full string serialization, not just the dump.
"""

import json
import unittest
from datetime import datetime

from ollama._types import SystemOneRequest

from nacremancer.session.scene import SceneContext
from nacremancer.session.session import Session

DAY = datetime(2026, 12, 6, 21, 30)


def to_systemone_request(scene: SceneContext, utterance: str) -> SystemOneRequest:
    # Mirrors ollama Client.systemone(): state wraps scene verbatim.
    return SystemOneRequest(
        model="kev:0.8b-mxfp8",
        state={"scene": scene, "context": {}, "current utterance": utterance},
        questions={},
    )


class TestSceneSerialization(unittest.TestCase):
    def test_scene_survives_full_json_path(self):
        session = Session(
            "seed", scene_description="late night at home", clock=lambda: DAY
        )
        # A greeted session always has an opening assistant turn before the
        # first real user input.
        session.add_assistant("hi")
        session.add_user("hello")
        session.add_assistant("hey")

        req = to_systemone_request(session.scene(), "good night")
        payload = json.loads(json.dumps(req.model_dump(exclude_none=True)))

        scene = payload["state"]["scene"]
        self.assertEqual(scene["description"], "late night at home")
        self.assertEqual(scene["context"]["time"], DAY.isoformat())
        self.assertEqual(scene["context"]["turns"], 1)


if __name__ == "__main__":
    unittest.main()
