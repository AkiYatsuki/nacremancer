"""Specification for the opening prompt seed (issue #33).

The opening turn is the only turn with no assistant carrier for injected
context, so the seed itself must keep the model from narrating a scene or
inventing shared history. These tests pin the prompt contract that fixed it,
and are the regression guard if someone trims the persona later.
"""

from __future__ import annotations

from datetime import datetime

from nacremancer.session.opening import (
    build_opening_seed,
    inject_current_time,
    load_persona,
)

NOW = datetime(2026, 1, 2, 23, 40)
PERIOD = "deep night"

# Directives measured to remove scene narration / invented shared past at
# temperature 0.8 (issue #33). Keep them verbatim.
OUTPUT_FORMAT_RULES = (
    "Write only the words Nova says out loud, as direct dialogue to the user.",
    "Do not use asterisks.",
    "Do not set a scene.",
    "Do not invent a shared past, a meeting story, or earlier conversations.",
)


def test_inject_current_time_attaches_to_latest_assistant_turn():
    messages = [
        {"role": "user", "content": "seed"},
        {"role": "assistant", "content": "hey"},
        {"role": "user", "content": "what time is it?"},
    ]

    output = inject_current_time(messages, now=NOW, period=PERIOD)

    assert (
        "<current_time>\nIt is now 23:40, deep night.\n</current_time>"
        in output[1]["content"]
    )
    assert output[2] == messages[2]
    assert messages[1]["content"] == "hey"


def test_inject_current_time_skips_without_assistant_carrier():
    messages = [
        {"role": "user", "content": "seed"},
        {"role": "user", "content": "hello"},
    ]

    output = inject_current_time(messages, now=NOW, period=PERIOD)

    assert output == messages


def test_opening_seed_has_no_previous_session_block_by_default():
    seed = build_opening_seed("PERSONA TEXT", now=NOW, period=PERIOD)

    assert "[Previous Session" not in seed


def test_opening_seed_carries_last_scene_and_summary():
    seed = build_opening_seed(
        "PERSONA TEXT",
        now=NOW,
        period=PERIOD,
        previous_scene="In the kitchen, talking with the user.",
        previous_summary="We cooked dinner and talked about her new job.",
    )

    assert "[Previous Session: how it ended]" in seed
    assert "Last scene: In the kitchen, talking with the user." in seed
    assert "What happened: We cooked dinner and talked about her new job." in seed
    # The opening instruction still closes the prompt.
    assert seed.endswith("The user has connected. Initiate a natural conversation.")


def test_opening_seed_accepts_only_a_scene():
    seed = build_opening_seed(
        "PERSONA TEXT", now=NOW, period=PERIOD, previous_scene="At home."
    )

    assert "Last scene: At home." in seed
    assert "What happened:" not in seed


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


def test_persona_composes_core_and_chat_mode_only():
    from pathlib import Path

    persona_dir = Path("personas/example")
    core = (persona_dir / "core.md").read_text(encoding="utf-8").strip()
    chat_mode = Path("prompts/chat-mode.md").read_text(encoding="utf-8").strip()
    chat_mode = chat_mode.replace("{name}", "Nova")
    persona = load_persona()

    assert core in persona
    assert chat_mode in persona
    assert "# Dream Mode" not in persona


def test_opening_seed_carries_the_output_format_contract():
    # The persona lives in messages[0], so its rules reach the opening prompt
    # even though relationship context is skipped on that turn.
    seed = build_opening_seed(load_persona(), now=NOW, period=PERIOD)

    for rule in OUTPUT_FORMAT_RULES:
        assert rule in seed, rule
