"""Tests for #63: reproducible longitudinal acceptance evaluation."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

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
