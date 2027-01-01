"""nacremancer.chat.py process lifecycle tests."""

from __future__ import annotations

import unittest
from unittest.mock import patch

import nacremancer.chat as chat


class _FakeCompanion:
    def __init__(self, events: list[str]) -> None:
        self._events = events

    def opening(self) -> None:
        self._events.append("opening")

    def turn(self, user_input: str) -> None:
        self._events.append(f"turn:{user_input}")

    def close(self) -> None:
        self._events.append("close")

    def dream(self) -> list[dict]:
        self._events.append("dream")
        return []


class ChatLifecycleTest(unittest.TestCase):
    def test_main_closes_then_dreams_after_session(self):
        events: list[str] = []
        companion = _FakeCompanion(events)
        with (
            patch("nacremancer.chat.configure_debug", return_value=None),
            patch("nacremancer.chat.Companion.open", return_value=companion),
            patch("nacremancer.chat.companion_loop", side_effect=lambda c: events.append("loop")),
        ):
            chat.main([])

        self.assertEqual(events, ["opening", "loop", "close", "dream"])

    def test_companion_loop_turns_until_eof(self):
        events: list[str] = []
        companion = _FakeCompanion(events)
        inputs = iter(["hello", EOFError()])

        def fake_input(_prompt: str) -> str:
            value = next(inputs)
            if isinstance(value, Exception):
                raise value
            return value

        with patch("builtins.input", side_effect=fake_input):
            chat.companion_loop(companion)

        self.assertEqual(events, ["turn:hello"])


if __name__ == "__main__":
    unittest.main()
