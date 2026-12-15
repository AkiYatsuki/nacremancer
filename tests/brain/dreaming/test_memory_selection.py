"""Tests for bounded, algorithm-driven memory selection in Dreaming runs."""

from __future__ import annotations

import json
import sqlite3
from datetime import UTC, datetime

from brain.memory import Memory
from brain.memory.dreaming import (
    Dreaming,
    ExperienceQueue,
    select_memories,
)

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
        return _Response(self.responses.pop(0))


def _memory(memory_id: str, content: str, **overrides) -> dict:
    payload = {
        "id": memory_id,
        "content": content,
        "topic": None,
        "keywords": [],
        "with_whom": None,
        "happened_at": "2026-01-01T00:00:00+00:00",
        "recorded_at": "2026-01-01T00:00:00+00:00",
        "updated_at": "2026-01-01T00:00:00+00:00",
        "type": "knowledge",
        "lifecycle_state": "active",
        "importance": 0.0,
        "confidence": 0.5,
        "version": 1,
        "core_kind": None,
        "last_dreamed_at": None,
    }
    payload.update(overrides)
    return payload


def test_relevant_memory_ranks_above_unrelated():
    memories = [
        _memory("unrelated", "User prefers green tea in the afternoon."),
        _memory(
            "related",
            "User adopted a cat named Miso.",
            topic="pets",
            with_whom="subj_user",
            keywords=["cat", "Miso"],
        ),
    ]
    events = [
        {
            "content": "User takes Miso the cat to the vet.",
            "topic": "pets",
            "keywords": ["vet"],
            "with_whom": "subj_user",
        }
    ]
    selected = select_memories(memories, events, now=FIXED_NOW, limit=1)
    assert [memory["id"] for memory in selected] == ["related"]


def test_core_memory_wins_ties():
    memories = [
        _memory("plain", "User likes music."),
        _memory("core", "User likes music.", core_kind="user_pinned"),
    ]
    selected = select_memories(memories, [], now=FIXED_NOW, limit=1)
    assert [memory["id"] for memory in selected] == ["core"]


def test_selection_enforces_limit_and_token_budget():
    memories = [_memory(f"m{i}", f"Memory number {i}. " * 40) for i in range(4)]

    by_limit = select_memories(memories, [], now=FIXED_NOW, limit=2)
    assert len(by_limit) == 2

    by_tokens = select_memories(memories, [], now=FIXED_NOW, limit=10, max_tokens=10)
    assert len(by_tokens) == 1


def test_excluded_lifecycle_states_are_dropped():
    memories = [
        _memory("active", "User likes tea."),
        _memory("merged", "User likes tea.", lifecycle_state="merged"),
        _memory("rolled", "User likes tea.", lifecycle_state="rolled_back"),
    ]
    selected = select_memories(memories, [], now=FIXED_NOW, limit=10)
    assert [memory["id"] for memory in selected] == ["active"]


def test_rotation_revisits_old_memory():
    memories = [
        _memory("recent", "User likes music.", last_dreamed_at=FIXED_NOW.isoformat()),
        _memory(
            "old",
            "User likes music.",
            last_dreamed_at="2025-11-01T00:00:00+00:00",
        ),
    ]
    selected = select_memories(memories, [], now=FIXED_NOW, limit=1)
    assert [memory["id"] for memory in selected] == ["old"]


def test_selection_is_deterministic_and_preserves_snapshot_order():
    memories = [
        _memory("a", "User likes music."),
        _memory("b", "User likes music."),
        _memory("c", "User likes music."),
    ]
    first = select_memories(memories, [], now=FIXED_NOW, limit=10)
    second = select_memories(memories, [], now=FIXED_NOW, limit=10)
    assert (
        [m["id"] for m in first]
        == [m["id"] for m in second]
        == [
            "a",
            "b",
            "c",
        ]
    )


def _rows(path, sql, params=()):
    with sqlite3.connect(path) as conn:
        conn.row_factory = sqlite3.Row
        return conn.execute(sql, params).fetchall()


def test_dreaming_run_snapshots_selected_memories_and_marks_them_dreamed(
    tmp_path,
):
    path = tmp_path / "memory.sqlite3"
    memory = Memory(path)
    try:
        relevant_id = memory.remember(
            "User adopted a cat named Miso.",
            topic="pets",
            keywords=("cat", "Miso"),
            with_whom="subj_user",
            happened_at="2026-01-01T09:00:00+00:00",
        )
        unrelated_id = memory.remember(
            "User prefers green tea in the afternoon.",
            topic="preference",
            happened_at="2026-01-01T09:00:00+00:00",
        )
        with ExperienceQueue(memory) as queue:
            queue.enqueue(
                "User takes Miso the cat to the vet.",
                importance=2.0,
                source_id="src-1",
                topic="pets",
                keywords=("cat", "Miso"),
                with_whom="subj_user",
                timestamp="2026-01-01T10:00:00+00:00",
            )
            chat = _FakeChat(
                json.dumps({"knowledge": []}, ensure_ascii=False),
                json.dumps(
                    {
                        "associations": [],
                        "hypotheses": [],
                        "open_questions": [],
                    },
                    ensure_ascii=False,
                ),
            )
            with Dreaming(
                memory,
                chat_fn=chat,
                clock=_clock,
                memory_selection_limit=1,
            ) as dreaming:
                result = dreaming.run_once(run_id="run-select")

                assert result.status == "completed"
                prompt = chat.calls[0]["messages"][0]["content"]
                assert "User adopted a cat named Miso." in prompt
                assert "User prefers green tea in the afternoon." not in prompt

                run = dreaming.get_run("run-select")
                snapshot_ids = [item["id"] for item in run["snapshot"]["memories"]]
                assert snapshot_ids == [relevant_id]
                assert run["model_config"]["memory_selection"]["limit"] == 1

        rows = {
            row["id"]: row["last_dreamed_at"]
            for row in _rows(
                path,
                "SELECT id, last_dreamed_at FROM memory_entries",
            )
        }
        assert rows[relevant_id] is not None
        assert rows[unrelated_id] is None
    finally:
        memory.close()
