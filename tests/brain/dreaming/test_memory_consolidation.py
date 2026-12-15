"""Tests for #58: existing-memory consolidation, versions and staging."""

from __future__ import annotations

import json
import sqlite3
from datetime import UTC, datetime

from brain.memory import Memory
from brain.memory.dreaming import Dreaming, DreamingStore, ExperienceQueue

FIXED_NOW = datetime(2026, 3, 4, 5, 6, 7, tzinfo=UTC)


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


def _consolidation(changes=(), knowledge=()) -> str:
    return json.dumps(
        {"knowledge": list(knowledge), "memory_changes": list(changes)},
        ensure_ascii=False,
    )


def _exploration() -> str:
    return json.dumps(
        {"associations": [], "hypotheses": [], "open_questions": []},
        ensure_ascii=False,
    )


def _rows(path, sql, params=()):
    with sqlite3.connect(path) as conn:
        conn.row_factory = sqlite3.Row
        return conn.execute(sql, params).fetchall()


def test_merge_duplicates_auto_commits_with_evidence_reason_and_versions(tmp_path):
    path = tmp_path / "memory.sqlite3"
    memory = Memory(path)
    try:
        first = memory.remember("User likes tea.")
        second = memory.remember("User drinks tea every morning.")
        with ExperienceQueue(memory) as queue:
            event = queue.enqueue(
                "User said they drink tea every morning.",
                importance=2.0,
                source_id="src-1",
                timestamp="2026-03-01T08:00:00+00:00",
            )
            chat = _FakeChat(
                _consolidation(
                    changes=[
                        {
                            "operation": "merge",
                            "target_memory_ids": [first, second],
                            "proposed_content": "User drinks tea every morning.",
                            "change_reason": "two memories describe the same habit",
                            "evidence_ids": [event.id, first],
                            "confidence": 0.92,
                            "disputed": False,
                        }
                    ]
                ),
                _exploration(),
            )
            with Dreaming(memory, chat_fn=chat, clock=_clock) as dreaming:
                result = dreaming.run_once(run_id="run-merge")

        assert len(result.memory_change_ids) == 1
        assert result.staged_change_ids == ()
        rows = {
            row["id"]: dict(row)
            for row in _rows(
                path, "SELECT id, content, lifecycle_state, version FROM memory_entries"
            )
        }
        assert rows[first]["content"] == "User drinks tea every morning."
        assert rows[first]["lifecycle_state"] == "active"
        assert rows[first]["version"] == 2
        assert rows[second]["lifecycle_state"] == "merged"
        assert rows[second]["version"] == 2

        versions = _rows(
            path,
            "SELECT * FROM memory_versions WHERE dreaming_run_id = ? ORDER BY rowid",
            ("run-merge",),
        )
        assert len(versions) == 2
        primary_version = versions[0]
        assert primary_version["memory_id"] == first
        assert primary_version["previous_content"] == "User likes tea."
        assert primary_version["new_content"] == "User drinks tea every morning."
        assert primary_version["change_reason"].startswith("merge:")
        assert json.loads(primary_version["evidence_ids"])
        assert versions[1]["memory_id"] == second
        assert versions[1]["previous_content"] == "User drinks tea every morning."
        assert "merged_into" in versions[1]["change_reason"]

        evidence = _rows(
            path, "SELECT * FROM evidence WHERE memory_id = ?", (first,)
        )
        assert {row["source_event_id"] for row in evidence} == {event.id, first}

        # Raw experience events are never overwritten.
        raw_event = _rows(
            path, "SELECT content, processing_status FROM experience_events"
        )
        assert raw_event[0]["content"] == "User said they drink tea every morning."
        assert raw_event[0]["processing_status"] == "processed"
    finally:
        memory.close()


def test_compress_and_reinterpret_update_existing_memory_with_history(tmp_path):
    path = tmp_path / "memory.sqlite3"
    memory = Memory(path)
    try:
        long_memory = memory.remember(
            "User went to the market on Saturday, bought apples and bread, "
            "and talked about baking a pie with their sister."
        )
        with ExperienceQueue(memory) as queue:
            event = queue.enqueue(
                "User baked an apple pie with their sister.",
                importance=1.5,
                source_id="src-1",
            )
            chat = _FakeChat(
                _consolidation(
                    changes=[
                        {
                            "operation": "compress",
                            "target_memory_ids": [long_memory],
                            "proposed_content": (
                                "User bought apples and baked a pie with their sister."
                            ),
                            "change_reason": "keep key details only",
                            "evidence_ids": [event.id],
                            "confidence": 0.9,
                        },
                        {
                            "operation": "reinterpret",
                            "target_memory_ids": [long_memory],
                            "proposed_content": (
                                "User enjoys baking with their sister."
                            ),
                            "change_reason": "new event supports a stable interest",
                            "evidence_ids": [event.id, long_memory],
                            "confidence": 0.85,
                        },
                    ]
                ),
                _exploration(),
            )
            with Dreaming(memory, chat_fn=chat, clock=_clock) as dreaming:
                result = dreaming.run_once(run_id="run-change")

        assert len(result.memory_change_ids) == 2
        row = _rows(
            path, "SELECT content, version FROM memory_entries WHERE id = ?", (long_memory,)
        )[0]
        assert row["content"] == "User enjoys baking with their sister."
        assert row["version"] == 3
        versions = _rows(
            path,
            "SELECT previous_content, new_content, change_reason FROM memory_versions "
            "WHERE memory_id = ? ORDER BY rowid",
            (long_memory,),
        )
        assert len(versions) == 2
        assert versions[0]["previous_content"].startswith("User went to the market")
        assert versions[0]["new_content"].startswith("User bought apples")
        assert versions[1]["previous_content"].startswith("User bought apples")
        assert versions[1]["new_content"] == "User enjoys baking with their sister."
        assert {row["change_reason"].split(":", 1)[0] for row in versions} == {
            "compress",
            "reinterpret",
        }
    finally:
        memory.close()


def test_low_confidence_or_disputed_change_is_staged_and_can_be_accepted(tmp_path):
    path = tmp_path / "memory.sqlite3"
    memory = Memory(path)
    try:
        first = memory.remember("User seems to prefer quiet evenings.")
        second = memory.remember("User might be tired in the evenings.")
        with ExperienceQueue(memory) as queue:
            event = queue.enqueue(
                "User stayed home reading on Friday night.",
                importance=1.0,
                source_id="src-1",
            )
            chat = _FakeChat(
                _consolidation(
                    changes=[
                        {
                            "operation": "reinterpret",
                            "target_memory_ids": [first],
                            "proposed_content": "User values calm evenings.",
                            "change_reason": "tentative reinterpretation",
                            "evidence_ids": [event.id],
                            "confidence": 0.4,
                        },
                        {
                            "operation": "revise",
                            "target_memory_ids": [second],
                            "proposed_content": "User is often tired in the evenings.",
                            "change_reason": "conflicting signals",
                            "evidence_ids": [event.id],
                            "confidence": 0.95,
                            "disputed": True,
                        },
                    ]
                ),
                _exploration(),
            )
            with Dreaming(memory, chat_fn=chat, clock=_clock) as dreaming:
                result = dreaming.run_once(run_id="run-stage")

        assert len(result.staged_change_ids) == 2
        assert len(result.memory_change_ids) == 2
        with DreamingStore(path, clock=_clock) as store:
            pending = store.list_memory_changes(status="pending")
            assert len(pending) == 2
            assert all(item.status == "pending" for item in pending)
            # Not auto-committed.
            rows = {
                row["id"]: row["content"]
                for row in _rows(path, "SELECT id, content FROM memory_entries")
            }
            assert rows[first] == "User seems to prefer quiet evenings."
            assert rows[second] == "User might be tired in the evenings."

            reinterpret = next(
                item for item in pending if item.target_memory_ids == (first,)
            )
            accepted = store.accept_memory_change(reinterpret.id)
            assert accepted.status == "accepted"
            assert accepted.decided_at is not None
            rows = {
                row["id"]: row["content"]
                for row in _rows(path, "SELECT id, content FROM memory_entries")
            }
            assert rows[first] == "User values calm evenings."
            version = _rows(
                path,
                "SELECT previous_content, new_content, change_reason "
                "FROM memory_versions WHERE memory_id = ?",
                (first,),
            )
            assert len(version) == 1
            assert version[0]["previous_content"] == "User seems to prefer quiet evenings."
            assert version[0]["new_content"] == "User values calm evenings."
            assert version[0]["change_reason"].startswith("reinterpret:")
            assert _rows(
                path, "SELECT id FROM evidence WHERE memory_id = ?", (first,)
            )
            assert all(item.status == "pending" for item in store.list_memory_changes(status="pending"))
    finally:
        memory.close()


def test_staged_change_can_be_rejected_without_touching_memory(tmp_path):
    path = tmp_path / "memory.sqlite3"
    memory = Memory(path)
    try:
        existing = memory.remember("User likes coffee.")
        with ExperienceQueue(memory) as queue:
            event = queue.enqueue(
                "User tried matcha.", importance=1.0, source_id="src-1"
            )
            chat = _FakeChat(
                _consolidation(
                    changes=[
                        {
                            "operation": "revise",
                            "target_memory_ids": [existing],
                            "proposed_content": "User likes matcha more than coffee.",
                            "change_reason": "uncertain preference shift",
                            "evidence_ids": [event.id],
                            "confidence": 0.3,
                        }
                    ]
                ),
                _exploration(),
            )
            with Dreaming(memory, chat_fn=chat, clock=_clock) as dreaming:
                result = dreaming.run_once(run_id="run-reject")

        proposal_id = result.staged_change_ids[0]
        with DreamingStore(path, clock=_clock) as store:
            rejected = store.reject_memory_change(proposal_id)
            assert rejected.status == "rejected"
            assert rejected.decided_at is not None
            assert store.get_memory_change(proposal_id).status == "rejected"
        row = _rows(
            path,
            "SELECT content, version FROM memory_entries WHERE id = ?",
            (existing,),
        )[0]
        assert row["content"] == "User likes coffee."
        assert row["version"] == 1
        assert _rows(path, "SELECT id FROM memory_versions") == []
    finally:
        memory.close()
