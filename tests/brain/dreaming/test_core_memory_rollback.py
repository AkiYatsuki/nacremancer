"""Tests for #59: Core Memory protection, history and rollback."""

from __future__ import annotations

import json
import sqlite3
from datetime import UTC, datetime

import pytest

from brain.memory import Memory
from brain.memory.dreaming import (
    CoreMemoryProtectedError,
    Dreaming,
    DreamingStore,
    ExperienceQueue,
    MemoryDeletionNotAllowed,
    RollbackConflictError,
)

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


def _consolidation(changes=(), knowledge=(), core_proposals=()) -> str:
    return json.dumps(
        {
            "knowledge": list(knowledge),
            "memory_changes": list(changes),
            "core_memory_proposals": list(core_proposals),
        },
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


def test_three_core_memory_kinds_and_promotion_flow(tmp_path):
    path = tmp_path / "memory.sqlite3"
    memory = Memory(path)
    try:
        pinned = memory.remember("User's own pinned memory.")
        protected = memory.remember("Important constraint memory.")
        proposed = memory.remember("Ani thinks this matters.")
        rejected = memory.remember("Ani considered this but it was rejected.")
        with DreamingStore(path, clock=_clock) as store:
            store.mark_core_memory(
                pinned, kind="user_pinned", reason="user explicitly pinned"
            )
            store.mark_core_memory(
                protected,
                kind="system_protected",
                reason="protects source and version constraints",
            )
            proposal = store.propose_core_memory(
                proposed,
                reason="central to Ani's continuity",
                evidence_ids=[pinned],
                dreaming_run_id="run-1",
            )
            assert proposal.status == "pending"
            accepted = store.accept_core_memory_proposal(proposal.id)
            assert accepted.status == "accepted"

            other = store.propose_core_memory(rejected, reason="maybe important")
            rejected_proposal = store.reject_core_memory_proposal(other.id)
            assert rejected_proposal.status == "rejected"

            assert store.get_memory_record(pinned)["core_kind"] == "user_pinned"
            assert store.get_memory_record(protected)["core_kind"] == "system_protected"
            assert store.get_memory_record(proposed)["core_kind"] == "ani_proposed"
            assert store.get_memory_record(rejected)["core_kind"] is None
            with pytest.raises(ValueError):
                store.mark_core_memory(pinned, kind="not-a-kind")
    finally:
        memory.close()


def test_dreaming_can_propose_ani_core_memory(tmp_path):
    path = tmp_path / "memory.sqlite3"
    memory = Memory(path)
    try:
        important = memory.remember("User's sister Mia lives in Kyoto.")
        with ExperienceQueue(memory) as queue:
            event = queue.enqueue(
                "User said Mia is coming to visit.",
                importance=2.0,
                source_id="src-1",
            )
            chat = _FakeChat(
                _consolidation(
                    core_proposals=[
                        {
                            "memory_id": important,
                            "reason": "Mia is central to the user's life",
                            "evidence_ids": [event.id],
                        }
                    ]
                ),
                _exploration(),
            )
            with Dreaming(memory, chat_fn=chat, clock=_clock) as dreaming:
                result = dreaming.run_once(run_id="run-core")
        assert len(result.core_proposal_ids) == 1
        with DreamingStore(path, clock=_clock) as store:
            proposal = store.get_core_memory_proposal(result.core_proposal_ids[0])
            assert proposal.memory_id == important
            assert proposal.dreaming_run_id == "run-core"
            assert proposal.evidence_ids == (event.id,)
            assert proposal.status == "pending"
            accepted = store.accept_core_memory_proposal(proposal.id)
            assert accepted.status == "accepted"
            record = store.get_memory_record(important)
            assert record["core_kind"] == "ani_proposed"
            assert record["core_reason"] == "Mia is central to the user's life"
    finally:
        memory.close()


def test_core_memory_reinterpretation_keeps_original_source_and_history(tmp_path):
    path = tmp_path / "memory.sqlite3"
    memory = Memory(path)
    try:
        with ExperienceQueue(memory) as queue:
            first_event = queue.enqueue(
                "User got a cat named Miso.",
                importance=2.0,
                source_id="src-1",
            )
            first_chat = _FakeChat(
                _consolidation(
                    knowledge=[
                        {
                            "content": "User got a cat named Miso.",
                            "evidence_event_ids": [first_event.id],
                            "confidence": 0.95,
                            "topic": "pets",
                        }
                    ]
                ),
                _exploration(),
            )
            with Dreaming(memory, chat_fn=first_chat, clock=_clock) as dreaming:
                first_result = dreaming.run_once(run_id="run-1")
        memory_id = first_result.memory_ids[0]
        with DreamingStore(path, clock=_clock) as store:
            store.mark_core_memory(
                memory_id, kind="user_pinned", reason="user pinned Miso"
            )
        with ExperienceQueue(memory) as queue:
            second_event = queue.enqueue(
                "User clarified Miso is actually a dog.",
                importance=2.0,
                source_id="src-2",
            )
            second_chat = _FakeChat(
                _consolidation(
                    changes=[
                        {
                            "operation": "reinterpret",
                            "target_memory_ids": [memory_id],
                            "proposed_content": "User has a pet named Miso.",
                            "change_reason": "species detail was reinterpreted",
                            "evidence_ids": [second_event.id],
                            "confidence": 0.9,
                            "disputed": False,
                        }
                    ]
                ),
                _exploration(),
            )
            with Dreaming(memory, chat_fn=second_chat, clock=_clock) as dreaming:
                second_result = dreaming.run_once(run_id="run-2")
        assert len(second_result.memory_change_ids) == 1
        with DreamingStore(path, clock=_clock) as store:
            record = store.get_memory_record(memory_id)
            assert record["content"] == "User has a pet named Miso."
            assert record["core_kind"] == "user_pinned"
            versions = store.memory_versions_for(memory_id)
            assert [(v.version, v.previous_content, v.new_content) for v in versions] == [
                (1, None, "User got a cat named Miso."),
                (
                    2,
                    "User got a cat named Miso.",
                    "User has a pet named Miso.",
                ),
            ]
            assert versions[1].dreaming_run_id == "run-2"
            assert versions[1].evidence_ids
            evidence = store.evidence_for_memory(memory_id)
            assert evidence
            assert all(row["source_event_id"] for row in evidence)
            raw_events = _rows(path, "SELECT content FROM experience_events ORDER BY seq")
            assert [row["content"] for row in raw_events] == [
                "User got a cat named Miso.",
                "User clarified Miso is actually a dog.",
            ]
    finally:
        memory.close()


def test_dreaming_cannot_delete_or_downgrade_core_memory(tmp_path):
    path = tmp_path / "memory.sqlite3"
    memory = Memory(path)
    try:
        core_id = memory.remember("Core experience.")
        ordinary_id = memory.remember("Ordinary memory.")
        with DreamingStore(path, clock=_clock) as store:
            store.mark_core_memory(core_id, kind="system_protected")
            with pytest.raises(CoreMemoryProtectedError):
                store.delete_memory(core_id)
            with pytest.raises(CoreMemoryProtectedError):
                store.forget_memory(core_id, now="2099-01-01T00:00:00+00:00")
            with pytest.raises(MemoryDeletionNotAllowed):
                store.delete_memory(ordinary_id)
            report = store.apply_forgetting(
                now="2099-01-01T00:00:00+00:00"
            )
            assert core_id in report.protected_ids
            assert core_id not in report.dormant_ids
            assert report.deleted_ids == ()
            assert store.get_memory_record(core_id)["lifecycle_state"] == "active"
            assert store.get_memory_record(core_id)["content"] == "Core experience."
            assert store.get_memory_record(ordinary_id) is not None
    finally:
        memory.close()


def test_auto_committed_change_traceable_and_rollbackable(tmp_path):
    path = tmp_path / "memory.sqlite3"
    memory = Memory(path)
    try:
        memory_id = memory.remember("User seems to prefer quiet evenings.")
        with ExperienceQueue(memory) as queue:
            event = queue.enqueue(
                "User said they value calm evenings.",
                importance=1.5,
                source_id="src-1",
            )
            chat = _FakeChat(
                _consolidation(
                    changes=[
                        {
                            "operation": "reinterpret",
                            "target_memory_ids": [memory_id],
                            "proposed_content": "User values calm evenings.",
                            "change_reason": "new evidence clarifies preference",
                            "evidence_ids": [event.id],
                            "confidence": 0.9,
                            "disputed": False,
                        }
                    ]
                ),
                _exploration(),
            )
            with Dreaming(memory, chat_fn=chat, clock=_clock) as dreaming:
                result = dreaming.run_once(run_id="run-rollback")
        change_id = result.memory_change_ids[0]
        with DreamingStore(path, clock=_clock) as store:
            change = store.get_memory_change(change_id)
            assert change.status == "auto_committed"
            assert change.dreaming_run_id == "run-rollback"
            assert change.evidence_ids == (event.id,)
            assert store.list_memory_changes_for_memory(memory_id) == [change]

            rolled = store.rollback_memory_change(change_id)
            assert rolled.status == "rolled_back"
            record = store.get_memory_record(memory_id)
            assert record["content"] == "User seems to prefer quiet evenings."
            versions = store.memory_versions_for(memory_id)
            assert versions[-1].change_reason.startswith("rollback:")
            assert versions[-1].dreaming_run_id == "run-rollback"

            # Rollback to a historical version restores that content without
            # touching raw experience events.
            store.rollback_memory_version(memory_id, to_version=2)
            assert store.get_memory_record(memory_id)["content"] == (
                "User values calm evenings."
            )
            raw = _rows(path, "SELECT content FROM experience_events")
            assert raw[0]["content"] == "User said they value calm evenings."
    finally:
        memory.close()


def test_rollback_run_does_not_affect_unrelated_run(tmp_path):
    path = tmp_path / "memory.sqlite3"
    memory = Memory(path)
    try:
        first_memory = memory.remember("User likes tea.")
        second_memory = memory.remember("User likes coffee.")
        with ExperienceQueue(memory) as queue:
            event1 = queue.enqueue(
                "User drinks tea daily.", importance=1.5, source_id="src-1"
            )
            chat1 = _FakeChat(
                _consolidation(
                    changes=[
                        {
                            "operation": "revise",
                            "target_memory_ids": [first_memory],
                            "proposed_content": "User drinks tea daily.",
                            "change_reason": "confirmed habit",
                            "evidence_ids": [event1.id],
                            "confidence": 0.9,
                        }
                    ]
                ),
                _exploration(),
            )
            with Dreaming(memory, chat_fn=chat1, clock=_clock) as dreaming:
                run1 = dreaming.run_once(run_id="run-1")

            event2 = queue.enqueue(
                "User drinks coffee daily.", importance=1.5, source_id="src-2"
            )
            chat2 = _FakeChat(
                _consolidation(
                    changes=[
                        {
                            "operation": "revise",
                            "target_memory_ids": [second_memory],
                            "proposed_content": "User drinks coffee daily.",
                            "change_reason": "confirmed habit",
                            "evidence_ids": [event2.id],
                            "confidence": 0.9,
                        }
                    ]
                ),
                _exploration(),
            )
            with Dreaming(memory, chat_fn=chat2, clock=_clock) as dreaming:
                run2 = dreaming.run_once(run_id="run-2")

        with DreamingStore(path, clock=_clock) as store:
            affected = store.rollback_run("run-1")
            assert first_memory in affected
            assert store.get_memory_record(first_memory)["content"] == "User likes tea."
            assert store.get_memory_record(second_memory)["content"] == (
                "User drinks coffee daily."
            )
            assert store.get_memory_change(run2.memory_change_ids[0]).status == (
                "auto_committed"
            )
            assert store.get_memory_change(run1.memory_change_ids[0]).status == (
                "rolled_back"
            )
    finally:
        memory.close()


def test_rollback_conflict_when_memory_changed_by_later_edit(tmp_path):
    path = tmp_path / "memory.sqlite3"
    memory = Memory(path)
    try:
        memory_id = memory.remember("User likes tea.")
        with DreamingStore(path, clock=_clock) as store:
            first_change = _consolidation(
                changes=[
                    {
                        "operation": "revise",
                        "target_memory_ids": [memory_id],
                        "proposed_content": "User drinks tea daily.",
                        "change_reason": "first revision",
                        "evidence_ids": [memory_id],
                        "confidence": 0.9,
                    }
                ]
            )
        # Use two actual Dreaming runs to create a later edit on the same memory.
        with ExperienceQueue(memory) as queue:
            queue.enqueue("Event.", importance=1.0, source_id="src")
            chat = _FakeChat(first_change, _exploration())
            with Dreaming(memory, chat_fn=chat, clock=_clock) as dreaming:
                run = dreaming.run_once(run_id="run-conflict")
        with DreamingStore(path, clock=_clock) as store:
            # Simulate an unrelated later change by editing content directly.
            store._conn.execute(
                "UPDATE memory_entries SET content = ? WHERE id = ?",
                ("Changed elsewhere.", memory_id),
            )
            store._conn.commit()
            with pytest.raises(RollbackConflictError):
                store.rollback_memory_change(run.memory_change_ids[0])
    finally:
        memory.close()
