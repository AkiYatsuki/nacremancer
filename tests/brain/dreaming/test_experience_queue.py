"""Tests for #53: Experience Queue, trigger requests and wake-time capture."""

from __future__ import annotations

import sqlite3
from pathlib import Path
from types import SimpleNamespace

import pytest

from brain.memory import Memory
from brain.memory.dreaming import Dreaming, ExperienceQueue
from brain.system_one.notice import (
    Context,
    MemoryState,
    SystemOneScoreGate,
    notice,
)
from brain.system_one.notice_worker import NoticeJob
from runtime.companion import make_notice_runner
from session.session import Session


class _Message:
    def __init__(self, content: str) -> None:
        self.content = content


class _Response:
    def __init__(self, content: str) -> None:
        self.message = _Message(content)


class _FakeChat:
    def __init__(self, content: str) -> None:
        self.content = content
        self.calls: list[dict] = []

    def __call__(self, **kwargs):
        self.calls.append(kwargs)
        return _Response(self.content)


class _FakeSystemOne:
    def __init__(self, scores: dict[str, float]) -> None:
        self.scores = scores
        self.calls: list[dict] = []

    def __call__(self, **kwargs):
        from ollama._types import SystemOneScoreAnswer

        self.calls.append(kwargs)
        answers = {
            name: SystemOneScoreAnswer(
                type="score",
                score=score,
                legend={},
                probabilities={},
                confidence=1.0,
            )
            for name, score in self.scores.items()
        }
        return SimpleNamespace(answers=answers)


def _count_rows(path: Path, table: str) -> int:
    with sqlite3.connect(path) as conn:
        return conn.execute(f"SELECT COUNT(*) FROM {table}").fetchone()[0]


def test_enqueue_persists_fields_and_pending_after_reopen(tmp_path):
    path = tmp_path / "memory.sqlite3"
    memory = Memory(path)
    try:
        with ExperienceQueue(memory) as queue:
            event = queue.enqueue(
                "User adopted a cat named Miso.",
                importance=2.5,
                source_id="memory-1",
                timestamp="2026-01-01T10:00:00+00:00",
                topic="pets",
                keywords=["cat", "Miso", "cat"],
                with_whom="subj_user",
            )
            assert event.processing_status == "pending"
        with ExperienceQueue(path) as reopened:
            assert reopened.checkpoint() == 0
            events = reopened.pending(since_checkpoint=0)
            assert len(events) == 1
            stored = events[0]
            assert stored.id == event.id
            assert stored.seq == event.seq
            assert stored.content == "User adopted a cat named Miso."
            assert stored.importance == 2.5
            assert stored.source_id == "memory-1"
            assert stored.timestamp == "2026-01-01T10:00:00+00:00"
            assert stored.processing_status == "pending"
            assert stored.topic == "pets"
            assert stored.keywords == ("cat", "Miso")
            assert stored.with_whom == "subj_user"
    finally:
        memory.close()


def test_checkpoint_incremental_read_and_persisted_processing_status(tmp_path):
    path = tmp_path / "memory.sqlite3"
    with ExperienceQueue(path) as queue:
        first = queue.enqueue("one", importance=1.0, source_id="s1")
        second = queue.enqueue("two", importance=1.0, source_id="s2")
        third = queue.enqueue("three", importance=1.0, source_id="s3")

        assert [e.id for e in queue.pending(since_checkpoint=0)] == [
            first.id,
            second.id,
            third.id,
        ]
        assert [e.id for e in queue.pending(since_checkpoint=first.seq)] == [
            second.id,
            third.id,
        ]
        assert queue.mark_processed([first.id]) == 1
        assert [e.id for e in queue.pending(since_checkpoint=0)] == [
            second.id,
            third.id,
        ]

    with sqlite3.connect(path) as conn:
        status = conn.execute(
            "SELECT processing_status FROM experience_events WHERE id = ?",
            (first.id,),
        ).fetchone()[0]
    assert status == "processed"


def test_duplicate_and_out_of_order_writes_are_preserved(tmp_path):
    path = tmp_path / "memory.sqlite3"
    with ExperienceQueue(path) as queue:
        late = queue.enqueue(
            "same content",
            importance=1.0,
            source_id="same-source",
            timestamp="2026-01-02T00:00:00+00:00",
        )
        early = queue.enqueue(
            "same content",
            importance=1.0,
            source_id="same-source",
            timestamp="2026-01-01T00:00:00+00:00",
        )
        events = queue.pending(since_checkpoint=0)

    assert len(events) == 2
    assert events[0].id != events[1].id
    # Insertion order (seq) is preserved even though the timestamp is earlier.
    assert [event.id for event in events] == [late.id, early.id]
    assert all(event.content == "same content" for event in events)


def test_threshold_count_creates_pending_request_without_running(tmp_path):
    path = tmp_path / "memory.sqlite3"
    with ExperienceQueue(path) as queue:
        for index in range(9):
            queue.enqueue(f"ordinary {index}", importance=1.0, source_id=f"s{index}")
        assert queue.pending_dream() is None

        queue.enqueue("ordinary 9", importance=1.0, source_id="s9")
        request = queue.pending_dream()
        assert request is not None
        assert request.reason == "threshold_count"
        assert request.event_count == 10
        assert request.status == "pending"
        assert request.trigger_checkpoint == 0
        # Polling again reuses the open request instead of duplicating it.
        assert queue.pending_dream().id == request.id

    assert _count_rows(path, "dream_requests") == 1
    # Creating a request never starts a Dreaming run.
    assert _count_rows(path, "dreaming_runs") == 0


@pytest.mark.parametrize(
    ("importance", "count", "expected_reason"),
    [
        (3.5, 1, "high_priority"),
        (2.0, 5, "threshold_value"),
    ],
)
def test_high_priority_and_value_threshold_requests(
    tmp_path, importance, count, expected_reason
):
    path = tmp_path / "memory.sqlite3"
    with ExperienceQueue(path) as queue:
        for index in range(count):
            queue.enqueue(
                f"event {index}", importance=importance, source_id=f"s{index}"
            )
        request = queue.pending_dream()
        assert request is not None
        assert request.reason == expected_reason
        assert request.event_count == count


def test_completed_run_fulfills_pending_request(tmp_path, dream_request_statuses):
    path = tmp_path / "memory.sqlite3"
    memory = Memory(path)
    try:
        with ExperienceQueue(memory) as queue:
            for index in range(10):
                queue.enqueue(f"event {index}", importance=1.0, source_id=f"s{index}")
            request = queue.pending_dream()
            assert request is not None

            dreaming = Dreaming(memory, chat_fn=_FakeChat('{"knowledge": []}'))
            try:
                dreaming.run_once(run_id="run-fulfill")
            finally:
                dreaming.close()

            assert dream_request_statuses(path) == [
                ("fulfilled", request.trigger_checkpoint)
            ]
            assert queue.pending_dream() is None
    finally:
        memory.close()


def test_mark_processed_supersedes_request_and_retriggers(
    tmp_path, dream_request_statuses
):
    path = tmp_path / "memory.sqlite3"
    with ExperienceQueue(path) as queue:
        events = [
            queue.enqueue(f"event {i}", importance=1.0, source_id=f"s{i}")
            for i in range(10)
        ]
        first = queue.pending_dream()
        assert first is not None

        assert queue.mark_processed([event.id for event in events[:5]]) == 5
        # The old request was based on a stale pending set.
        assert dream_request_statuses(path) == [("superseded", 0)]

        for i in range(5):
            queue.enqueue(f"new {i}", importance=1.0, source_id=f"n{i}")
        second = queue.pending_dream()
        assert second is not None
        assert second.id != first.id
        assert second.event_count == 10
        assert dream_request_statuses(path) == [("superseded", 0), ("pending", 0)]


def test_pending_dream_handles_concurrent_request_race(
    tmp_path, monkeypatch, dream_request_statuses
):
    path = tmp_path / "memory.sqlite3"
    with ExperienceQueue(path) as queue:
        for index in range(10):
            queue.enqueue(f"event {index}", importance=1.0, source_id=f"s{index}")
        existing = queue._store.create_dream_request(
            reason="threshold_count",
            event_count=10,
            total_value=10.0,
            trigger_checkpoint=0,
        )
        calls: list[int] = []

        def find(checkpoint):
            calls.append(checkpoint)
            return None if len(calls) == 1 else existing

        monkeypatch.setattr(queue._store, "find_pending_dream_request", find)
        result = queue.pending_dream()

        assert result.id == existing.id
        assert len(calls) == 2
        assert dream_request_statuses(path) == [("pending", 0)]


def test_memory_state_capture_enqueues_experience(tmp_path):
    path = tmp_path / "memory.sqlite3"
    memory = Memory(path)
    try:
        with ExperienceQueue(memory) as queue:
            fake = _FakeChat(
                '{"content": "User plays jazz on weekends.", '
                '"topic": "music", "keywords": ["jazz", "weekend"]}'
            )
            state = MemoryState(memory, chat_fn=fake, experience_queue=queue)
            state.update(
                Context(
                    scene="Ani talking with the user",
                    dialogue={"User": "I play jazz on weekends."},
                    with_whom="subj_user",
                    importance=3.2,
                )
            )

            entry = memory.recall("jazz")[0]
            events = queue.pending(since_checkpoint=0)
            assert len(events) == 1
            event = events[0]
            assert event.content == "User plays jazz on weekends."
            assert event.source_id == entry.id
            assert event.importance == 3.2
            assert event.topic == "music"
            assert event.keywords == ("jazz", "weekend")
            assert event.with_whom == "subj_user"
    finally:
        memory.close()


def test_capture_rolls_back_memory_when_event_insert_fails(
    tmp_path, fail_sqlite_insert
):
    path = tmp_path / "memory.sqlite3"
    memory = Memory(path)
    try:
        with ExperienceQueue(memory) as queue:
            fake = _FakeChat(
                '{"content": "User plays jazz on weekends.", "topic": "music"}'
            )
            state = MemoryState(memory, chat_fn=fake, experience_queue=queue)
            context = Context(
                scene="Ani talking with the user",
                dialogue={"User": "I play jazz on weekends."},
                with_whom="subj_user",
                importance=3.2,
            )
            with fail_sqlite_insert(path, "experience_events"):
                with pytest.raises(sqlite3.IntegrityError):
                    state.update(context)

            assert memory.recall("jazz") == []
            assert queue.pending(since_checkpoint=0) == []

            state.update(context)

            assert len(memory.recall("jazz")) == 1
            assert len(queue.pending(since_checkpoint=0)) == 1
    finally:
        memory.close()


def test_notice_gate_score_becomes_experience_importance(tmp_path):
    path = tmp_path / "memory.sqlite3"
    memory = Memory(path)
    try:
        with ExperienceQueue(memory) as queue:
            fake_chat = _FakeChat('{"content": "User is learning Japanese."}')
            state = MemoryState(memory, chat_fn=fake_chat, experience_queue=queue)
            gate = SystemOneScoreGate(systemone_fn=_FakeSystemOne({"memory": 3.4}))
            notice(
                Context(
                    scene="scene",
                    dialogue={"User": "I'm learning Japanese."},
                    with_whom="subj_user",
                ),
                states=[state],
                gate=gate,
            )

            event = queue.pending(since_checkpoint=0)[0]
            assert event.content == "User is learning Japanese."
            assert event.importance == 3.4
    finally:
        memory.close()


def test_ephemeral_notice_runner_does_not_capture_experience(tmp_path):
    path = tmp_path / "memory.sqlite3"
    memory = Memory(path)
    try:
        with ExperienceQueue(memory) as queue:
            session = Session("seed", scene_description="room", who="subj_user")
            seen: list[dict] = []

            def fake_notice(context, **kwargs):
                seen.append(kwargs)

            runner = make_notice_runner(
                session=session,
                memory=memory,
                relationship=None,
                ephemeral=True,
                experience_queue=queue,
                notice_fn=fake_notice,
            )
            runner(
                NoticeJob(history=({"role": "user", "content": "hi"},)),
                lambda: None,
            )

            assert seen[0]["memory"] is None
            assert "experience_queue" not in seen[0]
            assert queue.pending(since_checkpoint=0) == []
    finally:
        memory.close()
