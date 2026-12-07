"""Specification for the opening prompt seed (issue #33).

The opening turn is the only turn with no assistant carrier for injected
context, so the seed itself must keep the model from narrating a scene or
inventing shared history. These tests pin the prompt contract that fixed it,
and are the regression guard if someone trims the persona later.
"""

from __future__ import annotations

from datetime import datetime

from session.opening import build_opening_seed, load_persona

NOW = datetime(2026, 1, 2, 23, 40)
PERIOD = "deep night"

# Directives measured to remove scene narration / invented shared past at
# temperature 0.8 (issue #33). Keep them verbatim.
OUTPUT_FORMAT_RULES = (
    "Write only the words Ani says out loud, as direct dialogue to the user.",
    "Do not use asterisks.",
    "Do not set a scene.",
    "Do not invent a shared past, a meeting story, or earlier conversations.",
)


def test_opening_seed_keeps_persona_and_appends_runtime_event():
    seed = build_opening_seed("PERSONA TEXT", now=NOW, period=PERIOD)

    assert seed.startswith("PERSONA TEXT")
    assert "[Runtime Event: USER_CONNECTED]" in seed
    assert "It is now 23:40, deep night." in seed
    assert "The user has connected. Initiate a natural conversation." in seed


def test_real_persona_declares_the_output_format_contract():
    persona = load_persona()

    assert "## Output format (always)" in persona
    for rule in OUTPUT_FORMAT_RULES:
        assert rule in persona, rule


def test_opening_seed_carries_the_output_format_contract():
    # The persona lives in messages[0], so its rules reach the opening prompt
    # even though relationship context is skipped on that turn.
    seed = build_opening_seed(load_persona(), now=NOW, period=PERIOD)

    for rule in OUTPUT_FORMAT_RULES:
        assert rule in seed, rule
