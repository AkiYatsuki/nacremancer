"""User-facing CLI contract tests."""

from __future__ import annotations

import os
from unittest.mock import patch

import nacremancer.cli as cli


class _FakeCompanion:
    def __init__(self, events: list[str], ephemeral: bool | None) -> None:
        self._events = events
        self.ephemeral = ephemeral

    def opening(self) -> None:
        self._events.append("opening")

    def turn(self, user_input: str) -> None:
        self._events.append(f"turn:{user_input}")

    def close(self) -> None:
        self._events.append("close")

    def dream(self) -> list[dict]:
        self._events.append("dream")
        return []


def test_run_command_selects_persona_and_runs_lifecycle():
    events: list[str] = []
    seen: dict[str, object] = {}

    def fake_open(*, ephemeral=None):
        seen["ephemeral"] = ephemeral
        seen["persona"] = os.environ.get("NACRE_PERSONA")
        return _FakeCompanion(events, ephemeral)

    with (
        patch.dict(os.environ, {}, clear=True),
        patch("nacremancer.cli.configure_debug", return_value=None),
        patch("nacremancer.cli.Companion.open", side_effect=fake_open),
        patch("nacremancer.cli.companion_loop", side_effect=lambda c: events.append("loop")),
    ):
        code = cli.main(["run", "--persona", "ani"])

    assert code == 0
    assert seen == {"ephemeral": None, "persona": "ani"}
    assert events == ["opening", "loop", "close", "dream"]


def test_run_command_supports_ephemeral_flag():
    events: list[str] = []
    seen: dict[str, object] = {}

    def fake_open(*, ephemeral=None):
        seen["ephemeral"] = ephemeral
        return _FakeCompanion(events, ephemeral)

    with (
        patch("nacremancer.cli.configure_debug", return_value=None),
        patch("nacremancer.cli.Companion.open", side_effect=fake_open),
        patch("nacremancer.cli.companion_loop", side_effect=lambda c: events.append("loop")),
    ):
        assert cli.main(["run", "--ephemeral"]) == 0

    assert seen["ephemeral"] is True
