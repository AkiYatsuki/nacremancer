"""Tests for #54: snapshot, conservative consolidation, transaction and retries."""

from __future__ import annotations

import json
import sqlite3
from datetime import UTC, datetime
from types import SimpleNamespace
from unittest.mock import patch

import pytest

from brain.memory import Memory
from brain.memory.dreaming import (
    Dreaming,
    DreamingProposalError,
    DreamingStore,
    ExperienceQueue,
)
from brain.memory.dreaming.store import StaleRunError

FIXED_NOW = datetime(2026, 1, 2, 3, 4, 5, tzinfo=UTC)


def _clock():
    return FIXED_NOW


class _Message:
    def __init__(self, content: str) -> None:
        self.content = content


class _Response:
    def __init__(self, content: str) -> None:
        self.message = _Message(content)


class _FakeChat:
    def __init__(self, *responses) -> None:
        self.responses = list(responses)
        self.calls: list[dict] = []

    def __call__(self, **kwargs):
        self.calls.append(kwargs)
        if not self.responses:
            raise AssertionError("unexpected extra model call")
        response = self.responses.pop(0)
        if isinstance(response, Exception):
            raise response
        return _Response(response)


def _knowledge(*items) -> str:
    return json.dumps({"knowledge": list(items)}, ensure_ascii=False)


def _exploration() -> str:
    return json.dumps(
        {"associations": [], "hypotheses": [], "open_questions": []},
        ensure_ascii=False,
    )


def _rows(path, sql, params=()):
    with sqlite3.connect(path) as conn:
        conn.row_factory = sqlite3.Row
        return conn.execute(sql, params).fetchall()


def test_run_freezes_snapshot_writes_knowledge_evidence_and_versions(tmp_path):
    path = tmp_path / "memory.sqlite3"
    memory = Memory(path)
    try:
        memory.remember(
            "User likes tea.",
            topic="preference",
            with_whom="subj_user",
            happened_at="2026-01-01T09:00:00+00:00",
        )
        with ExperienceQueue(memory) as queue:
            first = queue.enqueue(
                "User adopted a cat named Miso.",
                importance=2.5,
                source_id="src-1",
                timestamp="2026-01-01T10:00:00+00:00",
                with_whom="subj_user",
            )
            second = queue.enqueue(
                "User takes Miso to the vet on Fridays.",
                importance=1.0,
                source_id="src-2",
                timestamp="2026-01-01T11:00:00+00:00",
                with_whom="subj_user",
            )
            chat = _FakeChat(
                _knowledge(
                    {
                        "content": "User adopted a cat named Miso.",
                        "evidence_event_ids": [first.id],
                        "confidence": 0.9,
                        "topic": "pets",
                        "keywords": ["cat", "Miso"],
                    },
                    {
                        "content": "User takes Miso to the vet on Fridays.",
                        "evidence_event_ids": [second.id, first.id],
                        "confidence": 0.8,
                        "topic": "pets",
                        "keywords": ["vet"],
                    },
                ),
                _exploration(),
            )
            with Dreaming(memory, chat_fn=chat, clock=_clock) as dreaming:
                result = dreaming.run_once(run_id="run-1")

                assert result.status == "completed"
                assert len(result.memory_ids) == 2
                assert result.input_checkpoint == 0
                assert result.output_checkpoint == second.seq
                assert queue.checkpoint() == second.seq
                assert queue.pending() == []

                # Knowledge is visible through the normal Memory recall path.
                recalled = memory.recall("Miso")
                assert any(
                    entry.content == "User adopted a cat named Miso."
                    for entry in recalled
                )

                # Model call is conservative and sees both snapshot halves.
                call = chat.calls[0]
                assert call["format"] == "json"
                assert call["options"]["temperature"] <= 0.2
                prompt = call["messages"][0]["content"]
                assert "User adopted a cat named Miso." in prompt
                assert "User likes tea." in prompt

                run = dreaming.get_run("run-1")
                assert run["status"] == "completed"
                assert run["output_checkpoint"] == second.seq
                assert run["input_checkpoint"] == 0
                assert len(run["snapshot"]["events"]) == 2
                assert {event["id"] for event in run["snapshot"]["events"]} == {
                    first.id,
                    second.id,
                }
                assert any(
                    "User likes tea." in item["content"]
                    for item in run["snapshot"]["memories"]
                )
    finally:
        memory.close()

    evidence = _rows(
        path,
        "SELECT * FROM evidence WHERE memory_id = ? ORDER BY source_event_id",
        (result.memory_ids[0],),
    )
    assert len(evidence) == 1
    assert evidence[0]["source_event_id"] == first.id
    assert evidence[0]["excerpt"] == "User adopted a cat named Miso."
    assert evidence[0]["evidence_type"] == "experience_event"

    versions = _rows(
        path,
        "SELECT * FROM memory_versions WHERE dreaming_run_id = ? ORDER BY rowid",
        ("run-1",),
    )
    assert len(versions) == 2
    first_version = versions[0]
    assert first_version["memory_id"] == result.memory_ids[0]
    assert first_version["version"] == 1
    assert first_version["previous_content"] is None
    assert first_version["new_content"] == "User adopted a cat named Miso."
    assert first_version["change_reason"] == "dreaming_consolidation"
    evidence_ids = json.loads(first_version["evidence_ids"])
    assert evidence_ids == [evidence[0]["id"]]

    stored_memory = _rows(
        path,
        "SELECT type, lifecycle_state, importance, confidence, version, with_whom "
        "FROM memory_entries WHERE id = ?",
        (result.memory_ids[0],),
    )[0]
    assert stored_memory["type"] == "knowledge"
    assert stored_memory["lifecycle_state"] == "active"
    assert stored_memory["importance"] == 2.5
    assert stored_memory["confidence"] == 0.9
    assert stored_memory["version"] == 1
    assert stored_memory["with_whom"] == "subj_user"

    event_statuses = _rows(
        path, "SELECT DISTINCT processing_status FROM experience_events"
    )
    assert [row["processing_status"] for row in event_statuses] == ["processed"]


def test_hypotheses_and_unsupported_items_are_not_promoted(tmp_path):
    path = tmp_path / "memory.sqlite3"
    memory = Memory(path)
    try:
        with ExperienceQueue(memory) as queue:
            event = queue.enqueue(
                "User mentioned adopting a dog.",
                importance=2.0,
                source_id="src-1",
            )
            chat = _FakeChat(
                json.dumps(
                    {
                        "knowledge": [
                            {
                                "content": "User owns a dog.",
                                "evidence_event_ids": [event.id],
                                "confidence": 0.85,
                            },
                            {
                                "content": "User might be lonely.",
                                "type": "hypothesis",
                                "evidence_event_ids": [event.id],
                            },
                            {
                                "content": "User lives in Paris.",
                                "evidence_event_ids": ["invented-event"],
                            },
                            {
                                "content": "User claims something unsupported.",
                                "evidence_event_ids": [],
                            },
                        ],
                        "hypotheses": [
                            {"statement": "User is lonely.", "confidence": 0.9}
                        ],
                    },
                    ensure_ascii=False,
                ),
                _exploration(),
            )
            with Dreaming(memory, chat_fn=chat, clock=_clock) as dreaming:
                result = dreaming.run_once(run_id="run-hyp")

        assert len(result.memory_ids) == 1
        contents = [
            row["content"]
            for row in _rows(
                path, "SELECT content FROM memory_entries WHERE type = 'knowledge'"
            )
        ]
        assert contents == ["User owns a dog."]
        # The event still gets consumed once its valid knowledge committed.
        assert queue_checkpoint(path) == event.seq
    finally:
        memory.close()


def queue_checkpoint(path) -> int:
    with sqlite3.connect(path) as conn:
        row = conn.execute(
            "SELECT MAX(output_checkpoint) FROM dreaming_runs "
            "WHERE status = 'completed'"
        ).fetchone()
    return int(row[0] or 0)


def test_failed_run_keeps_snapshot_events_and_retry_is_idempotent(tmp_path):
    path = tmp_path / "memory.sqlite3"
    memory = Memory(path)
    try:
        with ExperienceQueue(memory) as queue:
            first = queue.enqueue(
                "User started learning Japanese.",
                importance=2.0,
                source_id="src-1",
            )
            chat = _FakeChat(
                "not json",
                _knowledge(
                    {
                        "content": "User is learning Japanese.",
                        "evidence_event_ids": [first.id],
                        "confidence": 0.8,
                    }
                ),
                _exploration(),
            )
            with Dreaming(memory, chat_fn=chat, clock=_clock) as dreaming:
                with pytest.raises(DreamingProposalError):
                    dreaming.run_once(run_id="run-retry")

                failed = dreaming.get_run("run-retry")
                assert failed["status"] == "failed"
                assert queue.pending(since_checkpoint=0) == [first]
                assert queue.checkpoint() == 0
                assert memory.recall("Japanese") == []

                # New event arrives after the failed run: the frozen snapshot
                # for this run must not absorb it.
                second = queue.enqueue(
                    "User bought a Japanese textbook.",
                    importance=1.0,
                    source_id="src-2",
                )

                result = dreaming.run_once(run_id="run-retry")
                assert result.status == "completed"
                assert result.output_checkpoint == first.seq
                assert queue.checkpoint() == first.seq
                assert [event.id for event in queue.pending()] == [second.id]

                retry_prompt = chat.calls[1]["messages"][0]["content"]
                assert "exploring" in chat.calls[2]["messages"][0]["content"]
                assert "User started learning Japanese." in retry_prompt
                assert "User bought a Japanese textbook." not in retry_prompt

                # Re-running a completed run returns the same result without
                # another model call or duplicate memory.
                calls_before = len(chat.calls)
                again = dreaming.run_once(run_id="run-retry")
                assert again == result
                assert len(chat.calls) == calls_before
                knowledge = _rows(
                    path,
                    "SELECT content FROM memory_entries WHERE type = 'knowledge'",
                )
                assert [row["content"] for row in knowledge] == [
                    "User is learning Japanese."
                ]
    finally:
        memory.close()


def test_commit_failure_rolls_back_everything_then_retry_succeeds(tmp_path):
    path = tmp_path / "memory.sqlite3"
    memory = Memory(path)
    try:
        memory.remember("Existing note.")
        with ExperienceQueue(memory) as queue:
            event = queue.enqueue(
                "User finished building a compiler.",
                importance=2.5,
                source_id="src-1",
            )
            chat = _FakeChat(
                _knowledge(
                    {
                        "content": "User finished building a compiler.",
                        "evidence_event_ids": [event.id],
                        "confidence": 0.9,
                    }
                ),
                _exploration(),
                _knowledge(
                    {
                        "content": "User finished building a compiler.",
                        "evidence_event_ids": [event.id],
                        "confidence": 0.9,
                    }
                ),
                _exploration(),
            )
            with Dreaming(memory, chat_fn=chat, clock=_clock) as dreaming:
                with patch.object(
                    DreamingStore,
                    "insert_memory_version",
                    side_effect=RuntimeError("disk full"),
                ):
                    with pytest.raises(RuntimeError, match="disk full"):
                        dreaming.run_once(run_id="run-commit")

                assert dreaming.get_run("run-commit")["status"] == "failed"
                assert queue.checkpoint() == 0
                assert queue.pending(since_checkpoint=0) == [event]
                assert _rows(path, "SELECT id FROM evidence") == []
                assert _rows(path, "SELECT id FROM memory_versions") == []
                knowledge = _rows(
                    path,
                    "SELECT content FROM memory_entries WHERE type = 'knowledge'",
                )
                assert knowledge == []

                result = dreaming.run_once(run_id="run-commit")
                assert result.status == "completed"
                assert len(result.memory_ids) == 1
                assert queue.checkpoint() == event.seq
                assert queue.pending(since_checkpoint=0) == []
                knowledge = _rows(
                    path,
                    "SELECT content FROM memory_entries WHERE type = 'knowledge'",
                )
                assert [row["content"] for row in knowledge] == [
                    "User finished building a compiler."
                ]
                assert len(_rows(path, "SELECT id FROM evidence")) == 1
                assert len(_rows(path, "SELECT id FROM memory_versions")) == 1
    finally:
        memory.close()


def test_run_with_no_pending_events_completes_without_model_call(tmp_path):
    path = tmp_path / "memory.sqlite3"
    memory = Memory(path)
    try:
        chat = _FakeChat()
        with Dreaming(memory, chat_fn=chat, clock=_clock) as dreaming:
            result = dreaming.run_once(run_id="run-empty")
            assert result.status == "completed"
            assert result.memory_ids == ()
            assert result.input_checkpoint == 0
            assert result.output_checkpoint == 0
            assert chat.calls == []
            assert dreaming.get_run("run-empty")["status"] == "completed"
    finally:
        memory.close()


def test_close_does_not_close_injected_store(tmp_path):
    path = tmp_path / "memory.sqlite3"
    memory = Memory(path)
    store = DreamingStore(path, clock=_clock)
    try:
        with Dreaming(memory, chat_fn=_FakeChat(), clock=_clock, store=store):
            pass
        # The injected store is still usable after Dreaming.__exit__.
        assert store.latest_checkpoint() == 0
    finally:
        store.close()
        memory.close()


def test_stale_retry_after_another_run_does_not_duplicate(tmp_path):
    path = tmp_path / "memory.sqlite3"
    memory = Memory(path)
    try:
        with ExperienceQueue(memory) as queue:
            event = queue.enqueue(
                "User adopted a cat.", importance=2.0, source_id="src-1"
            )
            response = _knowledge(
                {
                    "content": "User adopted a cat.",
                    "evidence_event_ids": [event.id],
                }
            )
            chat = _FakeChat(
                RuntimeError("model down"),
                response,
                _exploration(),
                response,
                _exploration(),
            )
            with Dreaming(memory, chat_fn=chat, clock=_clock) as dreaming:
                with pytest.raises(RuntimeError):
                    dreaming.run_once(run_id="run-stale")
                dreaming.run_once(run_id="run-fresh")
                with pytest.raises(StaleRunError):
                    dreaming.run_once(run_id="run-stale")

            assert (
                len(
                    _rows(
                        path,
                        "SELECT id FROM memory_entries WHERE type = 'knowledge'",
                    )
                )
                == 1
            )
            assert len(_rows(path, "SELECT id FROM evidence")) == 1
            assert len(_rows(path, "SELECT id FROM memory_versions")) == 1
    finally:
        memory.close()
