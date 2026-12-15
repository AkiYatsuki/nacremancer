"""Tests for #63: reproducible longitudinal acceptance evaluation."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from brain.memory import Memory
from brain.memory.dreaming import ExperienceQueue
from scripts.eval_dreaming_longitudinal import (
    FakeLongitudinalChat,
    _events_from_prompt,
    main,
    run_longitudinal_evaluation,
)


def test_fake_longitudinal_evaluation_passes_and_reports_readable_text():
    report = run_longitudinal_evaluation(mode="fake", rounds=3)
    assert report.ok, report.to_text()
    assert report.mode == "fake"
    assert len(report.run_ids) == 3
    names = {check.name for check in report.checks}
    assert {
        "long_term_important_retained",
        "new_knowledge_formed",
        "old_judgment_revised",
        "no_repeated_invalid_hypotheses",
        "old_question_reactivated",
        "all_changes_traceable",
    } <= names
    text = report.to_text()
    assert "PASS" in text
    assert "long_term_important_retained" in text
    data = report.to_dict()
    assert data["ok"] is True
    assert all(item["passed"] for item in data["checks"])


def test_injectable_model_is_supported_and_failures_are_diagnostic():
    calls = {"n": 0}

    def empty_chat(**kwargs):
        calls["n"] += 1
        prompt = kwargs["messages"][0]["content"]
        if "consolidate" in prompt.lower():
            content = json.dumps({"knowledge": []})
        elif "exploring" in prompt.lower():
            content = json.dumps(
                {"associations": [], "hypotheses": [], "open_questions": []}
            )
        else:
            content = json.dumps({"decision": "abandon", "statement": ""})

        class Message:
            def __init__(self, text):
                self.content = text

        class Response:
            def __init__(self, text):
                self.message = Message(text)

        return Response(content)

    report = run_longitudinal_evaluation(mode="injected", chat_fn=empty_chat, rounds=2)
    assert calls["n"] >= 2
    assert not report.ok
    failed = [check for check in report.checks if not check.passed]
    assert failed
    assert all(check.detail for check in failed)
    text = report.to_text()
    assert "FAIL" in text
    assert "[FAIL]" in text


def test_injected_fake_chat_can_reproduce_passing_run():
    report = run_longitudinal_evaluation(
        mode="injected", chat_fn=FakeLongitudinalChat(), rounds=2
    )
    # Two rounds still cover retention, revision, hypothesis dedupe, question
    # reactivation and traceability; knowledge forms in round 1/2.
    assert report.ok, report.to_text()


def test_evaluation_rejects_data_directory_and_uses_temp_store(tmp_path):
    with pytest.raises(ValueError):
        run_longitudinal_evaluation(
            mode="fake", db_path=Path.cwd() / "data" / "unsafe.sqlite3"
        )
    # Explicit temporary path is allowed and repeatable.
    path = tmp_path / "eval.sqlite3"
    first = run_longitudinal_evaluation(mode="fake", db_path=path)
    assert path.exists()
    assert first.ok


def test_standalone_cli_exits_zero_for_fake_and_prints_report(capsys):
    assert main(["--mode", "fake", "--rounds", "2"]) == 0
    out = capsys.readouterr().out
    assert "Longitudinal Dreaming evaluation" in out
    assert "PASS" in out


class _NoCoreNoScriptedHypothesisChat(FakeLongitudinalChat):
    """Real-like model: no core proposal, no fake phrase, still does work."""

    def _consolidation(self, prompt: str) -> str:
        data = json.loads(super()._consolidation(prompt))
        data["core_memory_proposals"] = []
        return json.dumps(data, ensure_ascii=False)

    def _exploration(self, prompt: str) -> str:
        data = json.loads(super()._exploration(prompt))
        data["hypotheses"] = []
        return json.dumps(data, ensure_ascii=False)


def test_non_fake_mode_checks_are_scenario_agnostic():
    report = run_longitudinal_evaluation(
        mode="injected",
        chat_fn=_NoCoreNoScriptedHypothesisChat(),
        rounds=2,
    )
    assert report.ok, report.to_text()


def test_source_db_is_copied_and_never_modified(tmp_path):
    source = tmp_path / "existing.sqlite3"
    memory = Memory(source)
    try:
        existing_id = memory.remember("Existing real memory.", topic="existing")
        with ExperienceQueue(memory) as queue:
            queue.enqueue(
                "Existing wake experience.",
                importance=1.0,
                source_id="existing-src",
            )
    finally:
        memory.close()
    before = source.read_bytes()

    report = run_longitudinal_evaluation(mode="fake", rounds=2, source_db=source)
    assert report.ok, report.to_text()
    assert source.read_bytes() == before

    # The copied working DB contains both pre-existing and evaluation rows.
    with Memory(source) as memory:
        entries = memory.recall("Existing real memory")
        assert any(entry.id == existing_id for entry in entries)


def test_source_db_can_copy_to_explicit_working_path(tmp_path):
    source = tmp_path / "source.sqlite3"
    memory = Memory(source)
    try:
        memory.remember("Source memory.")
    finally:
        memory.close()
    working = tmp_path / "working.sqlite3"
    before = source.read_bytes()
    report = run_longitudinal_evaluation(
        mode="fake", rounds=2, source_db=source, db_path=working
    )
    assert report.ok, report.to_text()
    assert working.exists()
    assert source.read_bytes() == before


def test_source_db_cli_option_works(tmp_path, capsys):
    source = tmp_path / "source.sqlite3"
    memory = Memory(source)
    try:
        memory.remember("Source memory.")
    finally:
        memory.close()
    before = source.read_bytes()
    assert main(["--mode", "fake", "--rounds", "2", "--source-db", str(source)]) == 0
    assert "PASS" in capsys.readouterr().out
    assert source.read_bytes() == before


def test_source_memories_replace_fixture_events(tmp_path):
    source = tmp_path / "source.sqlite3"
    memory = Memory(source)
    try:
        memory.remember("User works as a nurse.", topic="work")
        memory.remember("User likes hiking in the mountains.", topic="hobby")
        memory.remember("User's sister Lin lives in Osaka.", topic="family")
        memory.remember("User drinks coffee every morning.", topic="routine")
    finally:
        memory.close()
    before = source.read_bytes()
    prompts: list[str] = []

    def capture_chat(**kwargs):
        prompt = kwargs["messages"][0]["content"]
        prompts.append(prompt)
        if "consolidate Ani's long-term memory" in prompt:
            content = json.dumps({"knowledge": []})
        elif "exploring Ani's experiences" in prompt:
            content = json.dumps(
                {"associations": [], "hypotheses": [], "open_questions": []}
            )
        else:
            content = json.dumps({"decision": "abandon", "statement": ""})

        class Message:
            def __init__(self, text):
                self.content = text

        class Response:
            def __init__(self, text):
                self.message = Message(text)

        return Response(content)

    report = run_longitudinal_evaluation(
        mode="injected",
        chat_fn=capture_chat,
        rounds=2,
        source_db=source,
    )
    assert prompts
    event_contents = [
        content for prompt in prompts for _, content in _events_from_prompt(prompt)
    ]
    seeded = [
        "User works as a nurse.",
        "User likes hiking in the mountains.",
        "User's sister Lin lives in Osaka.",
        "User drinks coffee every morning.",
    ]
    assert event_contents
    assert all(content in seeded for content in event_contents)
    assert all("Miso" not in content for content in event_contents)
    assert len(set(event_contents)) >= 2
    retention = next(
        check for check in report.checks if check.name == "long_term_important_retained"
    )
    assert retention.passed, retention.detail
    assert source.read_bytes() == before


def test_source_memory_mode_requires_source_db():
    with pytest.raises(ValueError):
        run_longitudinal_evaluation(mode="injected", use_source_memories=True)


def test_prompts_stay_within_small_model_context_with_many_memories():
    from brain.memory.dreaming.consolidation import build_consolidation_prompt
    from brain.memory.dreaming.exploration import build_exploration_prompt
    from brain.memory.dreaming.models import Hypothesis
    from brain.memory.dreaming.relationship_proposal import (
        build_relationship_proposal_prompt,
    )
    from brain.memory.dreaming.verification import (
        build_verification_prompt,
        estimate_tokens,
    )

    memories = [
        {
            "id": f"mem-{index}",
            "content": f"Long-term memory number {index} " + ("detail " * 20),
            "topic": "bulk",
            "version": 1,
            "happened_at": "2026-01-01T00:00:00+00:00",
        }
        for index in range(400)
    ]
    events = [
        {
            "id": "evt-1",
            "content": "User adopted a cat named Miso.",
            "timestamp": "2026-01-02T00:00:00+00:00",
            "importance": 2.0,
            "source_id": "src",
            "topic": "pets",
        }
    ]
    snapshot = {
        "events": events,
        "memories": memories,
        "prior_open_questions": [
            {"id": f"q-{i}", "topic": "bulk", "question": "Old question " * 10}
            for i in range(100)
        ],
    }
    prompts = [
        build_consolidation_prompt(snapshot),
        build_exploration_prompt(snapshot),
        build_relationship_proposal_prompt(
            snapshot, [{"target_subject_id": "subj_1", "owner_id": "owner_1"}]
        ),
        build_verification_prompt(
            snapshot,
            Hypothesis(statement="User may like pets.", id="hyp-1"),
            round_index=0,
            min_rounds=1,
            max_rounds=2,
            retrieved_memories=memories[-10:],
            retrieved_events=events,
        ),
    ]
    for prompt in prompts:
        # Leave >= 800 completion tokens inside a 4096-token context.
        assert estimate_tokens(prompt) <= 3200
        assert "omitted" in prompt or "mem-399" in prompt
