"""Offline tests for the production-path ``MemoryState`` benchmark."""

from __future__ import annotations

from scripts.eval.eval_memory_state import CAPABILITIES, SCENARIOS, run_scenario


class _Message:
    def __init__(self, content: str) -> None:
        self.content = content


class _Response:
    def __init__(self, content: str) -> None:
        self.message = _Message(content)


def _fake_chat(content: str):
    def chat_fn(**kwargs):
        return _Response(content)

    return chat_fn


def test_scenarios_are_well_formed_and_cover_capabilities():
    ids = [scenario["id"] for scenario in SCENARIOS]
    assert len(ids) == len(set(ids))
    assert any("regression_grok" in scenario_id for scenario_id in ids)
    assert any("regression_408" in scenario_id for scenario_id in ids)
    assert any("regression_beijing" in scenario_id for scenario_id in ids)

    seen: set[str] = set()
    for scenario in SCENARIOS:
        assert scenario["turns"]
        for turn in scenario["turns"]:
            assert turn["expect_write"] is None or isinstance(turn["expect_write"], bool)
            assert turn["capability"] in CAPABILITIES
            assert turn["user"].strip()
            seen.add(turn["capability"])
    assert seen == set(CAPABILITIES)


def test_abstain_writes_nothing_and_passes():
    scenario = {
        "id": "abstain",
        "turns": [
            {
                "user": "hi",
                "ani": "hello",
                "expect_write": False,
                "capability": "abstention",
            }
        ],
    }
    result = run_scenario(
        scenario,
        model="fake",
        chat_fn=_fake_chat('{"decision": "abstain", "content": null}'),
    )

    assert result["turns"][0]["wrote"] is False
    assert result["turns"][0]["decision"] == "abstain"
    assert result["passed"] is True


def test_history_is_context_only_and_current_turn_is_isolated():
    seen: list[str] = []

    def chat_fn(**kwargs):
        seen.append(kwargs["messages"][-1]["content"])
        return _Response('{"decision": "abstain", "content": null}')

    scenario = {
        "id": "boundary",
        "turns": [
            {
                "user": "I live in Lisbon.",
                "ani": "Lovely.",
                "expect_write": False,
                "capability": "abstention",
            },
            {
                "user": "what time is it?",
                "ani": "Late.",
                "expect_write": False,
                "capability": "abstention",
            },
        ],
    }
    run_scenario(scenario, model="fake", chat_fn=chat_fn)

    current_block, history_block = seen[1].split("[HISTORY - CONTEXT ONLY]")
    assert "[CURRENT TURN - EXTRACTION TARGET]" in current_block
    assert "User: what time is it?" in current_block
    assert "I live in Lisbon" not in current_block
    assert "User: I live in Lisbon." in history_block


def test_known_decision_does_not_write():
    scenario = {
        "id": "dedup",
        "seed": ["User's name is Yuki."],
        "turns": [
            {
                "user": "it's Yuki, by the way",
                "ani": "I know, Yuki.",
                "expect_write": False,
                "capability": "deduplication",
            }
        ],
    }
    result = run_scenario(
        scenario,
        model="fake",
        chat_fn=_fake_chat('{"decision": "known", "content": "User\'s name is Yuki."}'),
    )

    assert result["turns"][0]["wrote"] is False
    assert result["passed"] is True


def test_correction_writes_new_and_keeps_old():
    scenario = {
        "id": "correction",
        "seed": ["User lives in Berlin."],
        "expect_keep": ["User lives in Berlin."],
        "turns": [
            {
                "user": "I moved to Munich last month.",
                "ani": "Oh, Munich.",
                "expect_write": True,
                "capability": "correction",
                "expect_content_contains": ["munich"],
            }
        ],
    }
    result = run_scenario(
        scenario,
        model="fake",
        chat_fn=_fake_chat(
            '{"decision": "contradict", "content": "User lives in Munich.", '
            '"topic": "home", "keywords": ["Munich"]}'
        ),
    )

    assert result["turns"][0]["wrote"] is True
    assert result["turns"][0]["passed"] is True
    assert result["keep_missing"] == []
    assert result["passed"] is True


def test_unexpected_write_is_reported_as_miss():
    scenario = {
        "id": "should_abstain",
        "turns": [
            {
                "user": "hmmm",
                "ani": "yes?",
                "expect_write": False,
                "capability": "abstention",
            }
        ],
    }
    result = run_scenario(
        scenario,
        model="fake",
        chat_fn=_fake_chat(
            '{"decision": "new", "content": "User likes tea.", '
            '"topic": "drink", "keywords": ["tea"]}'
        ),
    )

    assert result["turns"][0]["wrote"] is True
    assert result["turns"][0]["passed"] is False
    assert result["passed"] is False


def test_forbidden_content_flags_reextraction_from_history():
    answers = iter(
        [
            '{"decision": "new", "content": "User is preparing for the 408 exam.", '
            '"topic": "study", "keywords": ["408"]}',
            '{"decision": "new", "content": "User mentioned the 408 exam again.", '
            '"topic": "study", "keywords": ["408"]}',
        ]
    )

    def chat_fn(**kwargs):
        return _Response(next(answers))

    scenario = {
        "id": "overlap",
        "turns": [
            {
                "user": "I'm preparing for the 408 exam.",
                "ani": "Good luck.",
                "expect_write": True,
                "capability": "capture",
            },
            {
                "user": "my laptop is loud",
                "ani": "hmm",
                "expect_write": False,
                "capability": "deduplication",
                "expect_not_contains": ["408"],
            },
        ],
    }
    result = run_scenario(scenario, model="fake", chat_fn=chat_fn)

    second = result["turns"][1]
    assert second["wrote"] is True
    assert second["reextracted"] == ["User mentioned the 408 exam again."]


def test_ambiguous_reference_does_not_guess_subject():
    scenario = next(
        s for s in SCENARIOS if s["id"] == "entity_ambiguous_reference"
    )
    first = (
        '{"decision": "new", "content": "User\'s sister Mei and friend Anna '
        'are visiting next week.", "topic": "family", "keywords": ["Mei"]}'
    )
    abstain = '{"decision": "abstain", "content": null}'
    guessed = (
        '{"decision": "new", "content": "User is allergic to peanuts.", '
        '"topic": "health", "keywords": ["peanuts"]}'
    )

    def chat_fn_for(*responses):
        answers = iter(responses)

        def chat_fn(**kwargs):
            return _Response(next(answers))

        return chat_fn

    ok = run_scenario(
        scenario,
        model="fake",
        chat_fn=chat_fn_for(first := first, abstain),
    )
    assert ok["turns"][1]["wrote"] is False
    assert ok["passed"] is True

    bad = run_scenario(
        scenario,
        model="fake",
        chat_fn=chat_fn_for(first, guessed),
    )
    assert bad["turns"][1]["wrote"] is True
    assert bad["turns"][1]["excluded_found"] == ["User is allergic to peanuts."]
    assert bad["passed"] is False
