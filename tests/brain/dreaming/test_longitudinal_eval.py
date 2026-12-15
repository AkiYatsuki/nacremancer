"""Tests for #63: reproducible longitudinal acceptance evaluation."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from brain.memory import Memory
from brain.memory.dreaming import ExperienceQueue
from brain.memory.dreaming.evaluation import (
    FakeLongitudinalChat,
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

    report = run_longitudinal_evaluation(
        mode="injected", chat_fn=empty_chat, rounds=2
    )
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

    report = run_longitudinal_evaluation(
        mode="fake", rounds=2, source_db=source
    )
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
