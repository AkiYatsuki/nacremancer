"""Tests for #60: Active/Dormant lifecycle and Evidence Archive."""

from __future__ import annotations

import json
from datetime import UTC, datetime

from brain.memory import Memory
from brain.memory.dreaming import (
    Dreaming,
    DreamingStore,
    ExperienceQueue,
    ForgettingPolicy,
    RollbackConflictError,
)

OLD = "2026-01-01T00:00:00+00:00"
FUTURE = "2027-06-01T00:00:00+00:00"


class _Message:
    def __init__(self, content: str) -> None:
        self.content = content


class _Response:
    def __init__(self, content: str) -> None:
        self.message = _Message(content)


class _FakeChat:
    def __init__(self, *responses) -> None:
        self.responses = list(responses)

    def __call__(self, **kwargs):
        response = self.responses.pop(0)
        return _Response(response)


def _consolidation(knowledge=()) -> str:
    return json.dumps({"knowledge": list(knowledge)}, ensure_ascii=False)


def _exploration() -> str:
    return json.dumps(
        {"associations": [], "hypotheses": [], "open_questions": []},
        ensure_ascii=False,
    )


def test_time_decay_moves_ordinary_memory_to_dormant_and_archives_evidence(tmp_path):
    path = tmp_path / "memory.sqlite3"
    memory = Memory(path, clock=lambda: datetime(2026, 1, 1, tzinfo=UTC))
    try:
        old_id = memory.remember(
            "User once saw a blue bus.",
            happened_at=OLD,
            experience={"importance": 0.1},
        )
        important_id = memory.remember(
            "User's closest friend lives abroad.",
            happened_at=OLD,
            experience={"importance": 2.8},
        )
        with DreamingStore(path) as store:
            store.insert_evidence(
                evidence_id="ev-old",
                memory_id=old_id,
                source_event_id="event-old",
                evidence_type="experience_event",
                excerpt="User once saw a blue bus.",
                timestamp=OLD,
            )
            report = store.apply_forgetting(
                now=FUTURE, policy=ForgettingPolicy()
            )
            assert old_id in report.dormant_ids
            assert important_id not in report.dormant_ids
            assert report.deleted_ids == ()
            old_record = store.get_memory_record(old_id)
            assert old_record["lifecycle_state"] == "dormant"
            assert old_record["content"] == "User once saw a blue bus."
            assert store.get_memory_record(important_id)["lifecycle_state"] == "active"
            # Evidence is archived, not deleted, and hidden from daily lookups.
            assert store.evidence_for_memory(old_id) == []
            archived = store.read_evidence_archive(memory_id=old_id)
            assert len(archived) == 1
            assert archived[0]["id"] == "ev-old"
            assert archived[0]["archived"] == 1
            # Dormant memory is not returned by everyday recall.
            assert memory.recall("blue bus") == []
    finally:
        memory.close()


def test_core_memory_is_protected_from_decay_even_if_manually_dormant(tmp_path):
    path = tmp_path / "memory.sqlite3"
    memory = Memory(path, clock=lambda: datetime(2026, 1, 1, tzinfo=UTC))
    try:
        core_id = memory.remember("Core Memory keeps its meaning.", happened_at=OLD)
        with DreamingStore(path) as store:
            store.mark_core_memory(core_id, kind="user_pinned")
            report = store.apply_forgetting(now=FUTURE)
            assert core_id in report.protected_ids
            assert core_id not in report.dormant_ids
            assert store.get_memory_record(core_id)["lifecycle_state"] == "active"
            # Even a corrupted/downgraded core row is restored to active.
            store._conn.execute(
                "UPDATE memory_entries SET lifecycle_state = 'dormant' "
                "WHERE id = ?",
                (core_id,),
            )
            store._conn.commit()
            report_two = store.apply_forgetting(now=FUTURE)
            assert core_id in report_two.reactivated_ids
            assert store.get_memory_record(core_id)["lifecycle_state"] == "active"
    finally:
        memory.close()


def test_dormant_memory_can_reactivate_and_be_recalled(tmp_path):
    path = tmp_path / "memory.sqlite3"
    memory = Memory(path, clock=lambda: datetime(2027, 6, 1, tzinfo=UTC))
    try:
        old_id = memory.remember(
            "User adopted a cat named Miso.",
            happened_at=OLD,
            experience={"importance": 0.1},
        )
        # recorded_at is owned by Memory.remember; use a store-level move via
        # forgetting instead so the row ages naturally.
        with DreamingStore(path) as store:
            store.forget_memory(old_id, now=FUTURE)
            assert store.get_memory_record(old_id)["lifecycle_state"] == "dormant"
            assert memory.recall("Miso cat") == []
            store.reactivate_memory(old_id, now=FUTURE)
            record = store.get_memory_record(old_id)
            assert record["lifecycle_state"] == "active"
            assert record["reactivation_count"] == 1
        recalled = memory.recall("Miso")
        assert any(entry.id == old_id for entry in recalled)
    finally:
        memory.close()


def test_new_evidence_reactivates_dormant_memory(tmp_path):
    path = tmp_path / "memory.sqlite3"
    memory = Memory(path, clock=lambda: datetime(2027, 6, 1, tzinfo=UTC))
    try:
        old_id = memory.remember("User knows a violinist.", happened_at=OLD)
        with DreamingStore(path) as store:
            store.forget_memory(old_id, now=FUTURE)
            assert store.get_memory_record(old_id)["lifecycle_state"] == "dormant"
            # New evidence timestamp after dormancy starts counts as activity.
            store.insert_evidence(
                evidence_id="ev-new",
                memory_id=old_id,
                source_event_id="event-new",
                evidence_type="experience_event",
                excerpt="User heard the violinist play.",
                timestamp="2027-06-02T00:00:00+00:00",
            )
            report = store.apply_forgetting(now="2027-07-01T00:00:00+00:00")
            assert old_id in report.reactivated_ids
            assert store.get_memory_record(old_id)["lifecycle_state"] == "active"
            assert store.evidence_for_memory(old_id)
    finally:
        memory.close()


def test_forgetting_never_deletes_and_evidence_archive_is_on_demand(tmp_path):
    path = tmp_path / "memory.sqlite3"
    memory = Memory(path, clock=lambda: datetime(2026, 1, 1, tzinfo=UTC))
    try:
        memory_id = memory.remember("Some ordinary detail.", happened_at=OLD)
        with DreamingStore(path) as store:
            store.insert_evidence(
                evidence_id="ev-1",
                memory_id=memory_id,
                source_event_id="event-1",
                evidence_type="experience_event",
                excerpt="Some ordinary detail.",
                timestamp=OLD,
            )
            archived = store.archive_evidence_for_memory(memory_id, now=FUTURE)
            assert archived == ["ev-1"]
            assert store.evidence_for_memory(memory_id) == []
            assert store.evidence_for_memory(memory_id, include_archived=True)[0][
                "excerpt"
            ] == "Some ordinary detail."
            archive = store.read_evidence_archive(limit=10)
            assert [row["id"] for row in archive] == ["ev-1"]
            store.forget_memory(memory_id, now=FUTURE)
            # Daily recall excludes the dormant memory and never injects the
            # Evidence Archive; only explicit on-demand reads return it.
            assert memory.recall("ordinary") == []
            assert store.read_evidence_archive(memory_id=memory_id)[0]["id"] == "ev-1"
    finally:
        memory.close()


def test_dreaming_run_applies_forgetting_and_reports_dormant_ids(tmp_path):
    path = tmp_path / "memory.sqlite3"
    memory = Memory(path, clock=lambda: datetime(2026, 1, 1, tzinfo=UTC))
    try:
        old_id = memory.remember("Old trivial fact.", happened_at=OLD)
        core_id = memory.remember("Core fact.", happened_at=OLD)
        with DreamingStore(path) as store:
            store.mark_core_memory(core_id, kind="system_protected")
        with ExperienceQueue(memory) as queue:
            queue.enqueue("New event.", importance=1.0, source_id="src")
            chat = _FakeChat(_consolidation(), _exploration())
            later = datetime(2027, 6, 1, tzinfo=UTC)
            with Dreaming(
                memory,
                chat_fn=chat,
                clock=lambda: later,
                forgetting_policy=ForgettingPolicy(),
            ) as dreaming:
                result = dreaming.run_once(run_id="run-forget")
        assert old_id in result.dormant_memory_ids
        assert core_id in result.reactivated_memory_ids or core_id not in result.dormant_memory_ids
        with DreamingStore(path) as store:
            assert store.get_memory_record(old_id)["lifecycle_state"] == "dormant"
            assert store.get_memory_record(core_id)["lifecycle_state"] == "active"
    finally:
        memory.close()
