"""Tests for #62: crash recovery, idempotency and scoped rollback."""

from __future__ import annotations

import json
import re
import sqlite3
from datetime import UTC, datetime

import pytest

from brain.memory import Memory
from brain.memory.dreaming import (
    Dreaming,
    DreamingStore,
    ExperienceQueue,
    ReflectionBudget,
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


_EVENT_RE = re.compile(
    r"^- (?:event_id|id)=(?P<id>[^\s|]+) \| time=.*$", re.MULTILINE
)


class _StageChat:
    def __init__(
        self,
        *,
        crash_stage: str | None = None,
        crash_exception: BaseException | None = None,
        include_hypothesis: bool = False,
    ) -> None:
        self.crash_stage = crash_stage
        self.crash_exception = crash_exception
        self.include_hypothesis = include_hypothesis
        self.calls = 0
        self.crashed = False

    def __call__(self, **kwargs):
        prompt = kwargs["messages"][0]["content"]
        self.calls += 1
        if "You consolidate Ani's long-term memory" in prompt:
            stage = "consolidation"
        elif "You are exploring Ani's experiences" in prompt:
            stage = "exploration"
        elif "You are verifying a tentative Hypothesis" in prompt:
            stage = "verification"
        else:
            stage = "relationship_proposal"

        if (
            self.crash_stage == stage
            and not self.crashed
            and self.crash_exception is not None
        ):
            self.crashed = True
            raise self.crash_exception

        event_match = _EVENT_RE.search(prompt)
        event_id = event_match.group("id") if event_match else ""

        if stage == "consolidation":
            return _Response(
                json.dumps(
                    {
                        "knowledge": [
                            {
                                "content": "User adopted a cat named Miso.",
                                "evidence_event_ids": [event_id],
                                "confidence": 0.9,
                            }
                        ]
                    },
                    ensure_ascii=False,
                )
            )
        if stage == "exploration":
            hypotheses = []
            if self.include_hypothesis:
                hypotheses.append(
                    {
                        "statement": "User is tired.",
                        "supporting_evidence_ids": [event_id],
                        "confidence": 0.4,
                    }
                )
            return _Response(
                json.dumps(
                    {
                        "associations": [],
                        "hypotheses": hypotheses,
                        "open_questions": [],
                    },
                    ensure_ascii=False,
                )
            )
        if stage == "verification":
            return _Response(
                json.dumps(
                    {
                        "decision": "abandon",
                        "statement": "User is tired.",
                        "confidence": 0.1,
                        "supporting_evidence_ids": [],
                        "contradicting_evidence_ids": [],
                        "related_memory_ids": [],
                        "rationale": "not enough evidence",
                        "continue_reflection": False,
                    },
                    ensure_ascii=False,
                )
            )
        return _Response(json.dumps({"relationship_proposals": []}))


def _rows(path, sql, params=()):
    with sqlite3.connect(path) as conn:
        conn.row_factory = sqlite3.Row
        return conn.execute(sql, params).fetchall()


def _count(path, table):
    return _rows(path, f"SELECT COUNT(*) AS n FROM {table}")[0]["n"]


@pytest.mark.parametrize(
    ("crash_stage", "include_hypothesis", "relationship"),
    [
        ("consolidation", False, False),
        ("exploration", False, False),
        ("verification", True, False),
        ("relationship_proposal", False, True),
    ],
)
def test_process_kill_at_model_stage_recovers_without_loss_or_duplicates(
    tmp_path, crash_stage, include_hypothesis, relationship
):
    path = tmp_path / "memory.sqlite3"
    memory = Memory(path)
    try:
        with ExperienceQueue(memory) as queue:
            event = queue.enqueue(
                "User adopted a cat.", importance=1.0, source_id="src"
            )
            crashing_chat = _StageChat(
                crash_stage=crash_stage,
                crash_exception=KeyboardInterrupt("killed"),
                include_hypothesis=include_hypothesis,
            )
            relationship_context = (
                [{"target_subject_id": "subj_1", "owner_id": "owner_1"}]
                if relationship
                else None
            )
            budget = ReflectionBudget(min_rounds=1, max_rounds=1)
            with Dreaming(
                memory,
                chat_fn=crashing_chat,
                clock=_clock,
                reflection_budget=budget,
            ) as dreaming:
                with pytest.raises(KeyboardInterrupt):
                    dreaming.run_once(
                        run_id="run-crash",
                        relationship_context=relationship_context,
                    )
                assert queue.checkpoint() == 0
                assert queue.pending(since_checkpoint=0) == [event]
                assert _count(path, "memory_versions") == 0
                assert _rows(path, "SELECT status, output_checkpoint FROM dreaming_runs")[
                    0
                ]["status"] != "completed"
                # No partial proposal/exploration rows are visible.
                assert _count(path, "associations") == 0
                assert _count(path, "hypotheses") == 0
                assert _count(path, "relationship_proposals") == 0

                # Restart: same run_id reuses the frozen snapshot and completes.
                healthy_chat = _StageChat(
                    include_hypothesis=include_hypothesis
                )
                dreaming._chat = healthy_chat  # simulate fresh process model
                result = dreaming.run_once(run_id="run-crash")
                assert result.status == "completed"
                assert queue.checkpoint() == event.seq
                assert queue.pending() == []
                assert _count(path, "memory_versions") == 1
                assert _count(path, "memory_entries") == 1
                run = dreaming.get_run("run-crash")
                assert run["status"] == "completed"
                assert run["attempts"] == 2
                assert run["stage"] == "completed"
                assert run["output_checkpoint"] == event.seq
                if include_hypothesis:
                    assert len(result.hypothesis_ids) == 1
                    assert _count(path, "hypotheses") == 1

                # Idempotent completed retry: no model call, no duplicate rows.
                calls_before = healthy_chat.calls
                again = dreaming.run_once(run_id="run-crash")
                assert healthy_chat.calls == calls_before
                assert again.run_id == result.run_id
                assert again.memory_ids == result.memory_ids
                assert _count(path, "memory_versions") == 1
                assert _count(path, "memory_entries") == 1
    finally:
        memory.close()


def test_crash_during_commit_forgetting_rolls_back_atomically_and_recovers(
    tmp_path, monkeypatch
):
    path = tmp_path / "memory.sqlite3"
    memory = Memory(path)
    try:
        with ExperienceQueue(memory) as queue:
            event = queue.enqueue(
                "User adopted a cat.", importance=1.0, source_id="src"
            )
            import brain.memory.dreaming.store as store_module

            def boom(*args, **kwargs):
                raise RuntimeError("killed during forgetting")

            monkeypatch.setattr(store_module, "apply_forgetting_in_txn", boom)
            first_chat = _StageChat()
            with Dreaming(memory, chat_fn=first_chat, clock=_clock) as dreaming:
                with pytest.raises(RuntimeError):
                    dreaming.run_once(run_id="run-forgetting")

                # Whole commit rolled back: no knowledge/evidence/versions.
                assert queue.checkpoint() == 0
                assert queue.pending(since_checkpoint=0) == [event]
                assert _count(path, "memory_entries") == 0
                assert _count(path, "memory_versions") == 0
                assert _count(path, "evidence") == 0
                assert dreaming.get_run("run-forgetting")["status"] == "failed"

                monkeypatch.undo()
                result = dreaming.run_once(run_id="run-forgetting")
                assert result.status == "completed"
                assert queue.checkpoint() == event.seq
                assert _count(path, "memory_entries") == 1
                assert _count(path, "memory_versions") == 1
                assert dreaming.get_run("run-forgetting")["status"] == "completed"
                assert dreaming.get_run("run-forgetting")["attempts"] == 2
    finally:
        memory.close()


def test_recover_incomplete_runs_tracks_running_and_failed_runs(tmp_path):
    path = tmp_path / "memory.sqlite3"
    memory = Memory(path)
    try:
        with ExperienceQueue(memory) as queue:
            event = queue.enqueue(
                "User adopted a cat.", importance=1.0, source_id="src"
            )
            crashing = _StageChat(
                crash_stage="consolidation",
                crash_exception=KeyboardInterrupt(),
            )
            with Dreaming(memory, chat_fn=crashing, clock=_clock) as dreaming:
                with pytest.raises(KeyboardInterrupt):
                    dreaming.run_once(run_id="run-recover")
                assert [run["id"] for run in dreaming.recoverable_runs()] == [
                    "run-recover"
                ]
                dreaming._chat = _StageChat()
                results = dreaming.recover_incomplete_runs()
                assert [result.run_id for result in results] == ["run-recover"]
                assert queue.checkpoint() == event.seq
                assert dreaming.recoverable_runs() == []
    finally:
        memory.close()


def test_recovery_does_not_touch_foreground_session_state(tmp_path, monkeypatch):
    path = tmp_path / "memory.sqlite3"
    memory = Memory(path)
    try:
        summary_id = memory.remember("Session summary stays here.", topic="session_summary")
        scene_id = memory.remember("Session scene stays here.", topic="session_scene")
        with ExperienceQueue(memory) as queue:
            event = queue.enqueue(
                "User adopted a cat.", importance=1.0, source_id="src"
            )
            with Dreaming(
                memory,
                chat_fn=_StageChat(
                    crash_stage="consolidation",
                    crash_exception=KeyboardInterrupt(),
                ),
                clock=_clock,
            ) as dreaming:
                with pytest.raises(KeyboardInterrupt):
                    dreaming.run_once(run_id="run-foreground")
                dreaming._chat = _StageChat()
                dreaming.recover_run("run-foreground")
                assert queue.checkpoint() == event.seq
        rows = {
            row["id"]: row["content"]
            for row in _rows(path, "SELECT id, content FROM memory_entries")
        }
        assert rows[summary_id] == "Session summary stays here."
        assert rows[scene_id] == "Session scene stays here."
    finally:
        memory.close()


def test_crash_during_snapshot_leaves_no_partial_run_and_retry_succeeds(
    tmp_path, monkeypatch
):
    path = tmp_path / "memory.sqlite3"
    memory = Memory(path)
    try:
        with ExperienceQueue(memory) as queue:
            event = queue.enqueue(
                "User adopted a cat.", importance=1.0, source_id="src"
            )
            store = DreamingStore(path, clock=_clock)
            original_snapshot = store.memory_snapshot

            def boom_snapshot():
                raise RuntimeError("killed while freezing snapshot")

            monkeypatch.setattr(store, "memory_snapshot", boom_snapshot)
            with Dreaming(
                memory, chat_fn=_StageChat(), clock=_clock, store=store
            ) as dreaming:
                with pytest.raises(RuntimeError):
                    dreaming.run_once(run_id="run-snapshot")
                # No run row and no committed result, raw events preserved.
                assert store.list_runs() == []
                assert queue.pending(since_checkpoint=0) == [event]
                assert queue.checkpoint() == 0
                monkeypatch.setattr(store, "memory_snapshot", original_snapshot)
                result = dreaming.run_once(run_id="run-snapshot")
                assert result.status == "completed"
                assert queue.checkpoint() == event.seq
                assert _count(path, "memory_entries") == 1
            store.close()
    finally:
        memory.close()
