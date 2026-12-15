"""SQLite persistence for dreaming: queue, run ledger, evidence and versions.

Dreaming shares the memory database file (``Memory.path``) so a run can insert
long-term memories and advance its checkpoint in ONE SQLite transaction. The
connection is opened through :func:`brain.memory.store.open_connection` so the
schema migration is the single source of truth.
"""

from __future__ import annotations

import json
import sqlite3
import uuid
from dataclasses import replace
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from brain.memory.dreaming.consolidation import AUTO_COMMIT_MIN_CONFIDENCE
from brain.memory.dreaming.models import (
    Association,
    DreamingResult,
    DreamRequest,
    EvidenceProfile,
    ExperienceEvent,
    ExplorationProposal,
    Hypothesis,
    KnowledgeCandidate,
    MemoryChangeProposal,
    OpenQuestion,
    RelationshipUpdateProposal,
    VerificationOutcome,
    VerificationRound,
)
from brain.memory.store import open_connection


class StaleRunError(RuntimeError):
    """Snapshot input checkpoint or events were already consumed."""


def _split_keywords(raw: str | None) -> tuple[str, ...]:
    return tuple(word for word in (raw or "").split() if word)


def _json_list(raw: str | None) -> tuple[str, ...]:
    if not raw:
        return ()
    try:
        value = json.loads(raw)
    except json.JSONDecodeError:
        return ()
    if not isinstance(value, list):
        return ()
    return tuple(str(item) for item in value if str(item).strip())


def _clean_keywords(keywords: Any) -> tuple[str, ...]:
    if not keywords:
        return ()
    if isinstance(keywords, str):
        keywords = keywords.split()
    if not isinstance(keywords, (list, tuple)):
        return ()
    cleaned: list[str] = []
    for keyword in keywords:
        text = str(keyword).strip()
        if text and text not in cleaned:
            cleaned.append(text)
    return tuple(cleaned)


class DreamingStore:
    """Owns one sqlite3 connection to the shared memory database."""

    def __init__(self, path: str | Path, *, clock=datetime.now) -> None:
        self.path = Path(path)
        self._conn = open_connection(self.path)
        self._clock = clock

    def _now(self) -> str:
        return self._clock().astimezone(timezone.utc).isoformat()

    # -- experience queue --------------------------------------------------

    def enqueue_event(
        self,
        content: str,
        *,
        importance: float,
        source_id: str,
        timestamp: str | None = None,
        topic: str | None = None,
        keywords: Any = (),
        with_whom: str | None = None,
    ) -> ExperienceEvent:
        if not isinstance(content, str) or not content.strip():
            raise ValueError("experience content must be non-empty text")
        if not isinstance(source_id, str) or not source_id.strip():
            raise ValueError("experience source_id must be non-empty text")
        importance = float(importance)
        if importance < 0:
            raise ValueError("experience importance must be non-negative")
        event_id = uuid.uuid4().hex
        timestamp = timestamp or self._now()
        cleaned_keywords = _clean_keywords(keywords)
        topic = topic.strip() if isinstance(topic, str) and topic.strip() else None
        with_whom = (
            with_whom.strip()
            if isinstance(with_whom, str) and with_whom.strip()
            else None
        )
        with self._conn:
            cursor = self._conn.execute(
                "INSERT INTO experience_events "
                "(id, timestamp, content, importance, source_id, processing_status, "
                "topic, keywords, with_whom) "
                "VALUES (?, ?, ?, ?, ?, 'pending', ?, ?, ?)",
                (
                    event_id,
                    timestamp,
                    content.strip(),
                    importance,
                    source_id.strip(),
                    topic,
                    " ".join(cleaned_keywords),
                    with_whom,
                ),
            )
        return ExperienceEvent(
            seq=int(cursor.lastrowid),
            id=event_id,
            timestamp=timestamp,
            content=content.strip(),
            importance=importance,
            source_id=source_id.strip(),
            processing_status="pending",
            topic=topic,
            keywords=cleaned_keywords,
            with_whom=with_whom,
        )

    @staticmethod
    def _row_to_event(row: sqlite3.Row) -> ExperienceEvent:
        values = dict(row)
        values["keywords"] = _split_keywords(values.get("keywords"))
        return ExperienceEvent(**values)

    def pending_events(self, *, since_checkpoint: int = 0) -> list[ExperienceEvent]:
        rows = self._conn.execute(
            "SELECT seq, id, timestamp, content, importance, source_id, "
            "processing_status, topic, keywords, with_whom "
            "FROM experience_events "
            "WHERE seq > ? AND processing_status = 'pending' "
            "ORDER BY seq",
            (int(since_checkpoint),),
        ).fetchall()
        return [self._row_to_event(row) for row in rows]

    def mark_processed(self, event_ids: list[str] | tuple[str, ...]) -> int:
        """Mark events processed in their own transaction (queue-level API)."""
        ids = [str(event_id) for event_id in event_ids if str(event_id).strip()]
        if not ids:
            return 0
        placeholders = ",".join("?" for _ in ids)
        with self._conn:
            cursor = self._conn.execute(
                f"UPDATE experience_events SET processing_status = 'processed' "
                f"WHERE id IN ({placeholders}) AND processing_status = 'pending'",
                ids,
            )
            if cursor.rowcount:
                self._conn.execute(
                    "UPDATE dream_requests SET status = 'superseded' "
                    "WHERE status = 'pending' AND trigger_checkpoint = ?",
                    (self.latest_checkpoint(),),
                )
        return cursor.rowcount

    # -- pending dream requests --------------------------------------------

    @staticmethod
    def _row_to_request(row: sqlite3.Row) -> DreamRequest:
        return DreamRequest(**dict(row))

    def find_pending_dream_request(
        self, trigger_checkpoint: int
    ) -> DreamRequest | None:
        row = self._conn.execute(
            "SELECT id, created_at, status, reason, event_count, total_value, "
            "trigger_checkpoint FROM dream_requests "
            "WHERE status = 'pending' AND trigger_checkpoint = ? "
            "ORDER BY created_at DESC, id DESC LIMIT 1",
            (int(trigger_checkpoint),),
        ).fetchone()
        return self._row_to_request(row) if row is not None else None

    def create_dream_request(
        self,
        *,
        reason: str,
        event_count: int,
        total_value: float,
        trigger_checkpoint: int,
    ) -> DreamRequest:
        request = DreamRequest(
            id=uuid.uuid4().hex,
            created_at=self._now(),
            status="pending",
            reason=reason,
            event_count=int(event_count),
            total_value=float(total_value),
            trigger_checkpoint=int(trigger_checkpoint),
        )
        with self._conn:
            self._conn.execute(
                "INSERT INTO dream_requests "
                "(id, created_at, status, reason, event_count, total_value, "
                "trigger_checkpoint) VALUES (?, ?, ?, ?, ?, ?, ?)",
                (
                    request.id,
                    request.created_at,
                    request.status,
                    request.reason,
                    request.event_count,
                    request.total_value,
                    request.trigger_checkpoint,
                ),
            )
        return request

    # -- long-term memory snapshot ----------------------------------------

    def memory_snapshot(self) -> list[dict[str, Any]]:
        """Freeze current long-term memories as plain JSON-friendly dicts."""
        rows = self._conn.execute(
            "SELECT id, content, topic, keywords, with_whom, happened_at, "
            "recorded_at, type, lifecycle_state, importance, confidence, version "
            "FROM memory_entries ORDER BY happened_at, recorded_at, id"
        ).fetchall()
        memories: list[dict[str, Any]] = []
        for row in rows:
            values = dict(row)
            values["keywords"] = list(_split_keywords(values.get("keywords")))
            memories.append(values)
        return memories

    # -- run ledger --------------------------------------------------------

    def latest_checkpoint(self) -> int:
        row = self._conn.execute(
            "SELECT MAX(output_checkpoint) AS checkpoint FROM dreaming_runs "
            "WHERE status = 'completed' AND output_checkpoint IS NOT NULL"
        ).fetchone()
        value = row["checkpoint"] if row is not None else None
        return int(value or 0)

    def get_run(self, run_id: str) -> dict[str, Any] | None:
        row = self._conn.execute(
            "SELECT * FROM dreaming_runs WHERE id = ?", (run_id,)
        ).fetchone()
        if row is None:
            return None
        data = dict(row)
        for key in ("snapshot", "model_config", "resource_usage"):
            raw = data.get(key)
            if isinstance(raw, str) and raw:
                try:
                    data[key] = json.loads(raw)
                except json.JSONDecodeError:
                    pass
        return data

    def create_run(
        self,
        run_id: str,
        *,
        started_at: str,
        input_checkpoint: int,
        snapshot: dict[str, Any],
        model_config: dict[str, Any] | None = None,
    ) -> None:
        with self._conn:
            self._conn.execute(
                "INSERT INTO dreaming_runs "
                "(id, started_at, status, input_checkpoint, snapshot, model_config) "
                "VALUES (?, ?, 'running', ?, ?, ?)",
                (
                    run_id,
                    started_at,
                    int(input_checkpoint),
                    json.dumps(snapshot, ensure_ascii=False),
                    json.dumps(model_config or {}, ensure_ascii=False),
                ),
            )

    def mark_run_failed(self, run_id: str, *, error: str) -> None:
        with self._conn:
            self._conn.execute(
                "UPDATE dreaming_runs "
                "SET status = 'failed', error = ? "
                "WHERE id = ? AND status != 'completed'",
                (error, run_id),
            )

    # -- memory change proposals (#58) -------------------------------------

    @staticmethod
    def _row_to_memory_change(row: sqlite3.Row) -> MemoryChangeProposal:
        previous_raw = row["previous_versions"]
        try:
            previous_data = json.loads(previous_raw or "[]")
        except json.JSONDecodeError:
            previous_data = []
        previous: list[tuple[str, str]] = []
        if isinstance(previous_data, list):
            for item in previous_data:
                if isinstance(item, (list, tuple)) and len(item) == 2:
                    previous.append((str(item[0]), str(item[1])))
        return MemoryChangeProposal(
            id=row["id"],
            dreaming_run_id=row["dreaming_run_id"],
            operation=row["operation"],
            target_memory_ids=_json_list(row["target_memory_ids"]),
            proposed_content=row["proposed_content"],
            previous_versions=tuple(previous),
            change_reason=row["change_reason"],
            evidence_ids=_json_list(row["evidence_ids"]),
            confidence=float(row["confidence"]),
            disputed=bool(row["disputed"]),
            status=row["status"],
            created_at=row["created_at"],
            decided_at=row["decided_at"],
        )

    def _memory_row_in_txn(self, memory_id: str) -> sqlite3.Row | None:
        return self._conn.execute(
            "SELECT id, content, version, lifecycle_state FROM memory_entries "
            "WHERE id = ?",
            (memory_id,),
        ).fetchone()

    def _previous_versions_in_txn(
        self, target_ids: tuple[str, ...]
    ) -> tuple[tuple[str, str], ...]:
        previous: list[tuple[str, str]] = []
        for memory_id in target_ids:
            row = self._memory_row_in_txn(memory_id)
            if row is not None:
                previous.append((row["id"], row["content"]))
        return tuple(previous)

    def _insert_change_evidence_in_txn(
        self,
        *,
        memory_id: str,
        evidence_refs: tuple[str, ...],
        events: dict[str, dict[str, Any]],
        now: str,
    ) -> list[str]:
        evidence_ids: list[str] = []
        for ref in evidence_refs:
            event = events.get(ref)
            if event is None:
                row = self._conn.execute(
                    "SELECT id, content, timestamp FROM experience_events "
                    "WHERE id = ?",
                    (ref,),
                ).fetchone()
                if row is not None:
                    event = {
                        "id": row["id"],
                        "content": row["content"],
                        "timestamp": row["timestamp"],
                    }
            if event is not None:
                evidence_id = uuid.uuid4().hex
                self.insert_evidence(
                    evidence_id=evidence_id,
                    memory_id=memory_id,
                    source_event_id=event["id"],
                    evidence_type="experience_event",
                    excerpt=str(event.get("content", "")),
                    timestamp=str(event.get("timestamp", now)),
                )
                evidence_ids.append(evidence_id)
                continue
            row = self._memory_row_in_txn(ref)
            if row is None:
                continue
            evidence_id = uuid.uuid4().hex
            self.insert_evidence(
                evidence_id=evidence_id,
                memory_id=memory_id,
                source_event_id=row["id"],
                evidence_type="related_memory",
                excerpt=row["content"],
                timestamp=now,
            )
            evidence_ids.append(evidence_id)
        return evidence_ids

    def _apply_memory_change_in_txn(
        self,
        change: MemoryChangeProposal,
        *,
        run_id: str,
        now: str,
        events: dict[str, dict[str, Any]],
    ) -> None:
        rows = [self._memory_row_in_txn(tid) for tid in change.target_memory_ids]
        if not rows or any(row is None for row in rows):
            raise ValueError(
                f"cannot apply memory change {change.id!r}: target memory missing"
            )
        primary = rows[0]
        assert primary is not None
        primary_version = int(primary["version"] or 1)
        primary_old = primary["content"]
        self._conn.execute(
            "UPDATE memory_entries SET content = ?, version = ?, updated_at = ? "
            "WHERE id = ?",
            (
                change.proposed_content,
                primary_version + 1,
                now,
                primary["id"],
            ),
        )
        evidence_ids = self._insert_change_evidence_in_txn(
            memory_id=primary["id"],
            evidence_refs=change.evidence_ids,
            events=events,
            now=now,
        )
        self.insert_memory_version(
            version_id=uuid.uuid4().hex,
            memory_id=primary["id"],
            version=primary_version + 1,
            previous_content=primary_old,
            new_content=change.proposed_content,
            change_reason=f"{change.operation}: {change.change_reason}",
            evidence_ids=evidence_ids,
            dreaming_run_id=run_id,
            created_at=now,
        )
        for row in rows[1:]:
            assert row is not None
            version = int(row["version"] or 1)
            old_content = row["content"]
            self._conn.execute(
                "UPDATE memory_entries SET lifecycle_state = 'merged', "
                "version = ?, updated_at = ? WHERE id = ?",
                (version + 1, now, row["id"]),
            )
            merged_evidence = self._insert_change_evidence_in_txn(
                memory_id=row["id"],
                evidence_refs=change.evidence_ids,
                events=events,
                now=now,
            )
            self.insert_memory_version(
                version_id=uuid.uuid4().hex,
                memory_id=row["id"],
                version=version + 1,
                previous_content=old_content,
                new_content=old_content,
                change_reason=(
                    f"merged_into:{primary['id']} ({change.change_reason})"
                ),
                evidence_ids=merged_evidence,
                dreaming_run_id=run_id,
                created_at=now,
            )

    def _insert_memory_change_proposal_in_txn(
        self,
        change: MemoryChangeProposal,
        *,
        run_id: str,
        now: str,
        status: str,
        previous_versions: tuple[tuple[str, str], ...],
    ) -> str:
        change_id = change.id or uuid.uuid4().hex
        self._conn.execute(
            "INSERT INTO memory_change_proposals "
            "(id, dreaming_run_id, operation, target_memory_ids, "
            "proposed_content, previous_versions, change_reason, evidence_ids, "
            "confidence, disputed, status, created_at, decided_at) "
            "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, NULL)",
            (
                change_id,
                run_id,
                change.operation,
                json.dumps(list(change.target_memory_ids), ensure_ascii=False),
                change.proposed_content,
                json.dumps(
                    [[mid, content] for mid, content in previous_versions],
                    ensure_ascii=False,
                ),
                change.change_reason,
                json.dumps(list(change.evidence_ids), ensure_ascii=False),
                float(change.confidence),
                1 if change.disputed else 0,
                status,
                now,
            ),
        )
        return change_id

    def get_memory_change(self, change_id: str) -> MemoryChangeProposal | None:
        row = self._conn.execute(
            "SELECT * FROM memory_change_proposals WHERE id = ?", (change_id,)
        ).fetchone()
        return self._row_to_memory_change(row) if row is not None else None

    def list_memory_changes(
        self, *, status: str | None = None, run_id: str | None = None
    ) -> list[MemoryChangeProposal]:
        clauses: list[str] = []
        params: list[Any] = []
        if status is not None:
            clauses.append("status = ?")
            params.append(status)
        if run_id is not None:
            clauses.append("dreaming_run_id = ?")
            params.append(run_id)
        where = f" WHERE {' AND '.join(clauses)}" if clauses else ""
        rows = self._conn.execute(
            "SELECT * FROM memory_change_proposals"
            f"{where} ORDER BY created_at, rowid",
            params,
        ).fetchall()
        return [self._row_to_memory_change(row) for row in rows]

    def memory_changes_for_run(self, run_id: str) -> list[MemoryChangeProposal]:
        return self.list_memory_changes(run_id=run_id)

    def accept_memory_change(
        self, change_id: str, *, decided_at: str | None = None
    ) -> MemoryChangeProposal:
        """Apply one pending staged change with version history + evidence."""
        now = decided_at or self._now()
        with self._conn:
            self._conn.execute("BEGIN IMMEDIATE")
            row = self._conn.execute(
                "SELECT * FROM memory_change_proposals WHERE id = ?",
                (change_id,),
            ).fetchone()
            if row is None:
                raise KeyError(f"unknown memory change proposal {change_id!r}")
            if row["status"] != "pending":
                raise ValueError(
                    f"memory change {change_id!r} is {row['status']!r}, "
                    "not pending"
                )
            change = self._row_to_memory_change(row)
            run = self.get_run(row["dreaming_run_id"]) or {}
            snapshot = run.get("snapshot") or {}
            events = {
                event["id"]: event
                for event in snapshot.get("events", [])
                if isinstance(event, dict) and event.get("id")
            }
            self._apply_memory_change_in_txn(
                change,
                run_id=row["dreaming_run_id"],
                now=now,
                events=events,
            )
            self._conn.execute(
                "UPDATE memory_change_proposals "
                "SET status = 'accepted', decided_at = ? WHERE id = ?",
                (now, change_id),
            )
        return self.get_memory_change(change_id)  # type: ignore[return-value]

    def reject_memory_change(
        self, change_id: str, *, decided_at: str | None = None
    ) -> MemoryChangeProposal:
        """Reject one pending staged change without touching memory entries."""
        now = decided_at or self._now()
        with self._conn:
            cursor = self._conn.execute(
                "UPDATE memory_change_proposals "
                "SET status = 'rejected', decided_at = ? "
                "WHERE id = ? AND status = 'pending'",
                (now, change_id),
            )
            if cursor.rowcount != 1:
                row = self._conn.execute(
                    "SELECT status FROM memory_change_proposals WHERE id = ?",
                    (change_id,),
                ).fetchone()
                if row is None:
                    raise KeyError(
                        f"unknown memory change proposal {change_id!r}"
                    )
                raise ValueError(
                    f"memory change {change_id!r} is {row['status']!r}, "
                    "not pending"
                )
        return self.get_memory_change(change_id)  # type: ignore[return-value]

    # -- relationship update proposals (#61) -------------------------------

    @staticmethod
    def _row_to_relationship_proposal(
        row: sqlite3.Row,
    ) -> RelationshipUpdateProposal:
        try:
            dimension_updates = json.loads(row["dimension_updates"] or "{}")
        except json.JSONDecodeError:
            dimension_updates = {}
        try:
            assessments = json.loads(row["relationship_assessments"] or "[]")
        except json.JSONDecodeError:
            assessments = []
        try:
            attitude = (
                json.loads(row["other_attitude_estimate"])
                if row["other_attitude_estimate"]
                else None
            )
        except json.JSONDecodeError:
            attitude = None
        return RelationshipUpdateProposal(
            id=row["id"],
            dreaming_run_id=row["dreaming_run_id"],
            target_subject_id=row["target_subject_id"],
            owner_id=row["owner_id"],
            observations=_json_list(row["observations"]),
            change_reasons=_json_list(row["change_reasons"]),
            revisions=_json_list(row["revisions"]),
            dimension_updates=dimension_updates
            if isinstance(dimension_updates, dict)
            else {},
            relationship_assessments=assessments
            if isinstance(assessments, list)
            else [],
            other_attitude_estimate=attitude if isinstance(attitude, dict) else None,
            evidence_ids=_json_list(row["evidence_ids"]),
            reason=row["reason"],
            source=row["source"],
            status=row["status"],
            created_at=row["created_at"],
            decided_at=row["decided_at"],
            decision_reason=row["decision_reason"],
        )

    def _insert_relationship_proposals_in_txn(
        self,
        run_id: str,
        proposals: list[RelationshipUpdateProposal] | tuple[RelationshipUpdateProposal, ...],
        *,
        created_at: str,
    ) -> None:
        self._conn.execute(
            "DELETE FROM relationship_proposals WHERE dreaming_run_id = ?",
            (run_id,),
        )
        for item in proposals:
            self._conn.execute(
                "INSERT INTO relationship_proposals "
                "(id, dreaming_run_id, target_subject_id, owner_id, "
                "observations, change_reasons, revisions, dimension_updates, "
                "relationship_assessments, other_attitude_estimate, "
                "evidence_ids, reason, source, status, created_at, "
                "decided_at, decision_reason) "
                "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 'pending', ?, NULL, NULL)",
                (
                    item.id or uuid.uuid4().hex,
                    run_id,
                    item.target_subject_id,
                    item.owner_id,
                    json.dumps(list(item.observations), ensure_ascii=False),
                    json.dumps(list(item.change_reasons), ensure_ascii=False),
                    json.dumps(list(item.revisions), ensure_ascii=False),
                    json.dumps(item.dimension_updates, ensure_ascii=False),
                    json.dumps(item.relationship_assessments, ensure_ascii=False),
                    (
                        json.dumps(item.other_attitude_estimate, ensure_ascii=False)
                        if item.other_attitude_estimate is not None
                        else None
                    ),
                    json.dumps(list(item.evidence_ids), ensure_ascii=False),
                    item.reason,
                    item.source,
                    created_at,
                ),
            )

    def get_relationship_proposal(
        self, proposal_id: str
    ) -> RelationshipUpdateProposal | None:
        row = self._conn.execute(
            "SELECT * FROM relationship_proposals WHERE id = ?", (proposal_id,)
        ).fetchone()
        return self._row_to_relationship_proposal(row) if row is not None else None

    def list_relationship_proposals(
        self,
        *,
        status: str | None = None,
        run_id: str | None = None,
        target_subject_id: str | None = None,
    ) -> list[RelationshipUpdateProposal]:
        clauses: list[str] = []
        params: list[Any] = []
        if status is not None:
            clauses.append("status = ?")
            params.append(status)
        if run_id is not None:
            clauses.append("dreaming_run_id = ?")
            params.append(run_id)
        if target_subject_id is not None:
            clauses.append("target_subject_id = ?")
            params.append(target_subject_id)
        where = f" WHERE {' AND '.join(clauses)}" if clauses else ""
        rows = self._conn.execute(
            "SELECT * FROM relationship_proposals"
            f"{where} ORDER BY created_at, rowid",
            params,
        ).fetchall()
        return [self._row_to_relationship_proposal(row) for row in rows]

    def relationship_proposals_for_run(
        self, run_id: str
    ) -> list[RelationshipUpdateProposal]:
        return self.list_relationship_proposals(run_id=run_id)

    def update_relationship_proposal(
        self,
        proposal_id: str,
        *,
        status: str,
        decided_at: str | None = None,
        decision_reason: str | None = None,
    ) -> RelationshipUpdateProposal:
        if status not in (
            "pending",
            "staged",
            "accepted",
            "rejected",
        ):
            raise ValueError(f"invalid relationship proposal status {status!r}")
        now = decided_at or self._now()
        with self._conn:
            cursor = self._conn.execute(
                "UPDATE relationship_proposals "
                "SET status = ?, decided_at = ?, decision_reason = ? "
                "WHERE id = ?",
                (status, now, decision_reason, proposal_id),
            )
            if cursor.rowcount != 1:
                raise KeyError(f"unknown relationship proposal {proposal_id!r}")
        return self.get_relationship_proposal(proposal_id)  # type: ignore[return-value]

    # -- commit pieces (all called inside one transaction) -----------------

    def insert_memory(
        self,
        memory_id: str,
        candidate: KnowledgeCandidate,
        *,
        importance: float,
        now: str,
        with_whom: str | None = None,
    ) -> None:
        self._conn.execute(
            "INSERT INTO memory_entries "
            "(id, content, topic, keywords, with_whom, happened_at, recorded_at, "
            "type, lifecycle_state, importance, confidence, version, updated_at) "
            "VALUES (?, ?, ?, ?, ?, ?, ?, 'knowledge', 'active', ?, ?, 1, ?)",
            (
                memory_id,
                candidate.content,
                candidate.topic,
                " ".join(candidate.keywords),
                with_whom if with_whom is not None else candidate.with_whom,
                now,
                now,
                importance,
                candidate.confidence,
                now,
            ),
        )

    def insert_evidence(
        self,
        *,
        evidence_id: str,
        memory_id: str,
        source_event_id: str,
        evidence_type: str,
        excerpt: str,
        timestamp: str,
    ) -> None:
        self._conn.execute(
            "INSERT INTO evidence "
            "(id, memory_id, source_event_id, evidence_type, excerpt, timestamp) "
            "VALUES (?, ?, ?, ?, ?, ?)",
            (
                evidence_id,
                memory_id,
                source_event_id,
                evidence_type,
                excerpt,
                timestamp,
            ),
        )

    def insert_memory_version(
        self,
        *,
        version_id: str,
        memory_id: str,
        version: int,
        previous_content: str | None,
        new_content: str,
        change_reason: str | None,
        evidence_ids: list[str],
        dreaming_run_id: str,
        created_at: str,
    ) -> None:
        self._conn.execute(
            "INSERT INTO memory_versions "
            "(id, memory_id, version, previous_content, new_content, "
            "change_reason, evidence_ids, dreaming_run_id, created_at) "
            "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
            (
                version_id,
                memory_id,
                version,
                previous_content,
                new_content,
                change_reason,
                json.dumps(evidence_ids, ensure_ascii=False),
                dreaming_run_id,
                created_at,
            ),
        )

    def insert_exploration_in_txn(
        self,
        run_id: str,
        proposal: ExplorationProposal,
        *,
        created_at: str,
    ) -> tuple[tuple[str, ...], tuple[str, ...], tuple[str, ...]]:
        """Persist exploration proposals inside the caller's transaction."""
        for table in ("associations", "hypotheses", "open_questions"):
            self._conn.execute(
                f"DELETE FROM {table} WHERE dreaming_run_id = ?", (run_id,)
            )
        association_ids: list[str] = []
        for item in proposal.associations:
            record = replace(
                item,
                id=item.id or uuid.uuid4().hex,
                dreaming_run_id=run_id,
                created_at=item.created_at or created_at,
            )
            self._conn.execute(
                "INSERT INTO associations "
                "(id, dreaming_run_id, source_memory_id, target_memory_id, "
                "description, confidence, memory_ids, evidence_event_ids, "
                "topic, status, created_at) "
                "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (
                    record.id,
                    run_id,
                    record.source_memory_id,
                    record.target_memory_id,
                    record.description,
                    record.confidence,
                    json.dumps(list(record.memory_ids), ensure_ascii=False),
                    json.dumps(list(record.evidence_event_ids), ensure_ascii=False),
                    record.topic,
                    record.status,
                    record.created_at,
                ),
            )
            association_ids.append(record.id)

        hypothesis_ids: list[str] = []
        for item in proposal.hypotheses:
            record = replace(
                item,
                id=item.id or uuid.uuid4().hex,
                dreaming_run_id=run_id,
                created_at=item.created_at or created_at,
            )
            self._conn.execute(
                "INSERT INTO hypotheses "
                "(id, dreaming_run_id, statement, confidence, "
                "supporting_evidence_ids, contradicting_evidence_ids, "
                "related_memory_ids, topic, status, created_at, "
                "last_reviewed_at) "
                "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (
                    record.id,
                    run_id,
                    record.statement,
                    record.confidence,
                    json.dumps(
                        list(record.supporting_evidence_ids), ensure_ascii=False
                    ),
                    json.dumps(
                        list(record.contradicting_evidence_ids),
                        ensure_ascii=False,
                    ),
                    json.dumps(list(record.related_memory_ids), ensure_ascii=False),
                    record.topic,
                    record.status,
                    record.created_at,
                    record.last_reviewed_at,
                ),
            )
            hypothesis_ids.append(record.id)

        question_ids: list[str] = []
        for item in proposal.open_questions:
            record = replace(
                item,
                id=item.id or uuid.uuid4().hex,
                dreaming_run_id=run_id,
                created_at=item.created_at or created_at,
            )
            self._conn.execute(
                "INSERT INTO open_questions "
                "(id, dreaming_run_id, question, related_memory_ids, "
                "related_evidence_ids, current_hypothesis, topic, status, "
                "created_at) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (
                    record.id,
                    run_id,
                    record.question,
                    json.dumps(list(record.related_memory_ids), ensure_ascii=False),
                    json.dumps(list(record.related_evidence_ids), ensure_ascii=False),
                    record.current_hypothesis,
                    record.topic,
                    record.status,
                    record.created_at,
                ),
            )
            question_ids.append(record.id)
        return tuple(association_ids), tuple(hypothesis_ids), tuple(question_ids)

    def _insert_verification_in_txn(
        self,
        run_id: str,
        outcome: VerificationOutcome,
        *,
        created_at: str,
    ) -> None:
        """Persist verification rounds and final hypothesis/question state."""
        self._conn.execute(
            "DELETE FROM verification_rounds WHERE dreaming_run_id = ?",
            (run_id,),
        )
        for item in outcome.rounds:
            record = replace(
                item,
                id=item.id or uuid.uuid4().hex,
                dreaming_run_id=run_id,
                created_at=item.created_at or created_at,
            )
            self._conn.execute(
                "INSERT INTO verification_rounds "
                "(id, dreaming_run_id, hypothesis_id, round_index, decision, "
                "statement, confidence, supporting_evidence_ids, "
                "contradicting_evidence_ids, related_memory_ids, "
                "retrieved_memory_ids, retrieved_event_ids, question, rationale, "
                "continue_reflection, evidence_profile, created_at) "
                "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (
                    record.id,
                    run_id,
                    record.hypothesis_id,
                    int(record.round_index),
                    record.decision,
                    record.statement,
                    float(record.confidence),
                    json.dumps(
                        list(record.supporting_evidence_ids), ensure_ascii=False
                    ),
                    json.dumps(
                        list(record.contradicting_evidence_ids), ensure_ascii=False
                    ),
                    json.dumps(list(record.related_memory_ids), ensure_ascii=False),
                    json.dumps(list(record.retrieved_memory_ids), ensure_ascii=False),
                    json.dumps(list(record.retrieved_event_ids), ensure_ascii=False),
                    record.question,
                    record.rationale,
                    1 if record.continue_reflection else 0,
                    json.dumps(record.evidence_profile.as_dict(), ensure_ascii=False),
                    record.created_at,
                ),
            )

        for item in outcome.hypotheses:
            self._conn.execute(
                "UPDATE hypotheses SET statement = ?, confidence = ?, "
                "supporting_evidence_ids = ?, contradicting_evidence_ids = ?, "
                "related_memory_ids = ?, topic = ?, status = ?, "
                "last_reviewed_at = ? "
                "WHERE id = ? AND dreaming_run_id = ?",
                (
                    item.statement,
                    float(item.confidence),
                    json.dumps(list(item.supporting_evidence_ids), ensure_ascii=False),
                    json.dumps(
                        list(item.contradicting_evidence_ids), ensure_ascii=False
                    ),
                    json.dumps(list(item.related_memory_ids), ensure_ascii=False),
                    item.topic,
                    item.status,
                    item.last_reviewed_at or created_at,
                    item.id,
                    run_id,
                ),
            )

        for item in outcome.open_questions:
            record = replace(
                item,
                id=item.id or uuid.uuid4().hex,
                dreaming_run_id=run_id,
                created_at=item.created_at or created_at,
            )
            self._conn.execute(
                "INSERT INTO open_questions "
                "(id, dreaming_run_id, question, related_memory_ids, "
                "related_evidence_ids, current_hypothesis, topic, status, "
                "created_at) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (
                    record.id,
                    run_id,
                    record.question,
                    json.dumps(list(record.related_memory_ids), ensure_ascii=False),
                    json.dumps(list(record.related_evidence_ids), ensure_ascii=False),
                    record.current_hypothesis,
                    record.topic,
                    record.status,
                    record.created_at,
                ),
            )

    def verification_rounds_for_run(self, run_id: str) -> list[VerificationRound]:
        rows = self._conn.execute(
            "SELECT * FROM verification_rounds WHERE dreaming_run_id = ? "
            "ORDER BY rowid",
            (run_id,),
        ).fetchall()
        rounds: list[VerificationRound] = []
        for row in rows:
            try:
                profile_data = json.loads(row["evidence_profile"] or "{}")
            except json.JSONDecodeError:
                profile_data = {}
            rounds.append(
                VerificationRound(
                    id=row["id"],
                    dreaming_run_id=row["dreaming_run_id"],
                    hypothesis_id=row["hypothesis_id"],
                    round_index=int(row["round_index"]),
                    decision=row["decision"],
                    statement=row["statement"],
                    confidence=float(row["confidence"]),
                    supporting_evidence_ids=_json_list(row["supporting_evidence_ids"]),
                    contradicting_evidence_ids=_json_list(
                        row["contradicting_evidence_ids"]
                    ),
                    related_memory_ids=_json_list(row["related_memory_ids"]),
                    retrieved_memory_ids=_json_list(row["retrieved_memory_ids"]),
                    retrieved_event_ids=_json_list(row["retrieved_event_ids"]),
                    question=row["question"],
                    rationale=row["rationale"],
                    continue_reflection=bool(row["continue_reflection"]),
                    evidence_profile=EvidenceProfile.from_dict(profile_data),
                    created_at=row["created_at"],
                )
            )
        return rounds

    def associations_for_run(self, run_id: str) -> list[Association]:
        rows = self._conn.execute(
            "SELECT * FROM associations WHERE dreaming_run_id = ? ORDER BY rowid",
            (run_id,),
        ).fetchall()
        return [
            Association(
                id=row["id"],
                dreaming_run_id=row["dreaming_run_id"],
                source_memory_id=row["source_memory_id"],
                target_memory_id=row["target_memory_id"],
                description=row["description"],
                confidence=float(row["confidence"]),
                memory_ids=_json_list(row["memory_ids"]),
                evidence_event_ids=_json_list(row["evidence_event_ids"]),
                topic=row["topic"],
                status=row["status"],
                created_at=row["created_at"],
            )
            for row in rows
        ]

    def hypotheses_for_run(self, run_id: str) -> list[Hypothesis]:
        rows = self._conn.execute(
            "SELECT * FROM hypotheses WHERE dreaming_run_id = ? ORDER BY rowid",
            (run_id,),
        ).fetchall()
        return [
            Hypothesis(
                id=row["id"],
                dreaming_run_id=row["dreaming_run_id"],
                statement=row["statement"],
                confidence=float(row["confidence"]),
                supporting_evidence_ids=_json_list(row["supporting_evidence_ids"]),
                contradicting_evidence_ids=_json_list(
                    row["contradicting_evidence_ids"]
                ),
                related_memory_ids=_json_list(row["related_memory_ids"]),
                topic=row["topic"],
                status=row["status"],
                created_at=row["created_at"],
                last_reviewed_at=row["last_reviewed_at"],
            )
            for row in rows
        ]

    def open_questions_for_run(self, run_id: str) -> list[OpenQuestion]:
        rows = self._conn.execute(
            "SELECT * FROM open_questions WHERE dreaming_run_id = ? ORDER BY rowid",
            (run_id,),
        ).fetchall()
        return [
            OpenQuestion(
                id=row["id"],
                dreaming_run_id=row["dreaming_run_id"],
                question=row["question"],
                related_memory_ids=_json_list(row["related_memory_ids"]),
                related_evidence_ids=_json_list(row["related_evidence_ids"]),
                current_hypothesis=row["current_hypothesis"],
                topic=row["topic"],
                status=row["status"],
                created_at=row["created_at"],
            )
            for row in rows
        ]

    def mark_events_processed_in_txn(self, event_ids: list[str]) -> None:
        if not event_ids:
            return
        placeholders = ",".join("?" for _ in event_ids)
        self._conn.execute(
            f"UPDATE experience_events SET processing_status = 'processed' "
            f"WHERE id IN ({placeholders})",
            event_ids,
        )

    def complete_run_in_txn(
        self, run_id: str, *, output_checkpoint: int, completed_at: str
    ) -> None:
        cursor = self._conn.execute(
            "UPDATE dreaming_runs "
            "SET status = 'completed', completed_at = ?, output_checkpoint = ?, "
            "error = NULL WHERE id = ? AND status != 'completed'",
            (completed_at, int(output_checkpoint), run_id),
        )
        if cursor.rowcount != 1:
            raise StaleRunError(f"run {run_id} is not completable")

    def commit_run(
        self,
        run_id: str,
        *,
        snapshot: dict[str, Any],
        candidates: list[KnowledgeCandidate],
        input_checkpoint: int,
        output_checkpoint: int,
        completed_at: str,
        exploration: ExplorationProposal | None = None,
        verification: VerificationOutcome | None = None,
        memory_changes: list[MemoryChangeProposal] | None = None,
        relationship_proposals: list[RelationshipUpdateProposal] | None = None,
    ) -> tuple[str, ...]:
        """Write Knowledge, evidence, versions, processed state and run status.

        Everything happens inside a single transaction: if any insert or update
        fails, nothing from this run is visible and the checkpoint does not move.
        """
        events = {event["id"]: event for event in snapshot.get("events", [])}
        memory_ids: list[str] = []
        with self._conn:
            self._conn.execute("BEGIN IMMEDIATE")
            if self.latest_checkpoint() != int(input_checkpoint):
                raise StaleRunError(
                    f"run {run_id} snapshot checkpoint {input_checkpoint} is stale"
                )
            if events:
                placeholders = ",".join("?" for _ in events)
                pending = {
                    row["id"]
                    for row in self._conn.execute(
                        f"SELECT id FROM experience_events "
                        f"WHERE id IN ({placeholders}) "
                        f"AND processing_status = 'pending'",
                        list(events),
                    ).fetchall()
                }
                if pending != set(events):
                    raise StaleRunError(
                        f"run {run_id} snapshot events are no longer pending"
                    )
            for candidate in candidates:
                memory_id = uuid.uuid4().hex
                cited = [
                    events[event_id]
                    for event_id in candidate.evidence_event_ids
                    if event_id in events
                ]
                if not cited:
                    continue
                importance = max(float(event.get("importance", 0.0)) for event in cited)
                whos = {
                    event.get("with_whom") for event in cited if event.get("with_whom")
                }
                self.insert_memory(
                    memory_id,
                    candidate,
                    importance=importance,
                    now=completed_at,
                    with_whom=next(iter(whos)) if len(whos) == 1 else None,
                )
                evidence_ids: list[str] = []
                for event in cited:
                    evidence_id = uuid.uuid4().hex
                    self.insert_evidence(
                        evidence_id=evidence_id,
                        memory_id=memory_id,
                        source_event_id=event["id"],
                        evidence_type="experience_event",
                        excerpt=str(event.get("content", "")),
                        timestamp=str(event.get("timestamp", completed_at)),
                    )
                    evidence_ids.append(evidence_id)
                self.insert_memory_version(
                    version_id=uuid.uuid4().hex,
                    memory_id=memory_id,
                    version=1,
                    previous_content=None,
                    new_content=candidate.content,
                    change_reason="dreaming_consolidation",
                    evidence_ids=evidence_ids,
                    dreaming_run_id=run_id,
                    created_at=completed_at,
                )
                memory_ids.append(memory_id)
            for change in memory_changes or []:
                previous_versions = self._previous_versions_in_txn(
                    change.target_memory_ids
                )
                low_risk = (
                    not change.disputed
                    and float(change.confidence) >= AUTO_COMMIT_MIN_CONFIDENCE
                )
                status = "auto_committed" if low_risk else "pending"
                change_id = self._insert_memory_change_proposal_in_txn(
                    change,
                    run_id=run_id,
                    now=completed_at,
                    status=status,
                    previous_versions=previous_versions,
                )
                if low_risk:
                    staged = replace(change, id=change_id)
                    self._apply_memory_change_in_txn(
                        staged,
                        run_id=run_id,
                        now=completed_at,
                        events=events,
                    )
            self.insert_exploration_in_txn(
                run_id,
                exploration or ExplorationProposal(),
                created_at=completed_at,
            )
            if verification is not None:
                self._insert_verification_in_txn(
                    run_id,
                    verification,
                    created_at=completed_at,
                )
            self._insert_relationship_proposals_in_txn(
                run_id,
                relationship_proposals or (),
                created_at=completed_at,
            )
            self.mark_events_processed_in_txn(list(events))
            self._conn.execute(
                "UPDATE dream_requests SET status = 'fulfilled' "
                "WHERE status = 'pending' AND trigger_checkpoint = ?",
                (int(input_checkpoint),),
            )
            self.complete_run_in_txn(
                run_id,
                output_checkpoint=output_checkpoint,
                completed_at=completed_at,
            )
        return tuple(memory_ids)

    def memory_ids_for_run(self, run_id: str) -> tuple[str, ...]:
        rows = self._conn.execute(
            "SELECT memory_id FROM memory_versions WHERE dreaming_run_id = ? "
            "ORDER BY rowid",
            (run_id,),
        ).fetchall()
        return tuple(row["memory_id"] for row in rows)

    def result_for_run(self, run: dict[str, Any]) -> DreamingResult:
        run_id = str(run["id"])
        memory_ids = self.memory_ids_for_run(run_id)
        output = run.get("output_checkpoint")
        return DreamingResult(
            run_id=run_id,
            status=str(run["status"]),
            memory_ids=memory_ids,
            input_checkpoint=int(run.get("input_checkpoint") or 0),
            output_checkpoint=int(output) if output is not None else None,
            association_ids=tuple(
                item.id for item in self.associations_for_run(run_id)
            ),
            hypothesis_ids=tuple(item.id for item in self.hypotheses_for_run(run_id)),
            open_question_ids=tuple(
                item.id for item in self.open_questions_for_run(run_id)
            ),
            verification_round_ids=tuple(
                item.id for item in self.verification_rounds_for_run(run_id)
            ),
            memory_change_ids=tuple(
                item.id for item in self.memory_changes_for_run(run_id)
            ),
            staged_change_ids=tuple(
                item.id
                for item in self.memory_changes_for_run(run_id)
                if item.status == "pending"
            ),
            relationship_proposal_ids=tuple(
                item.id for item in self.relationship_proposals_for_run(run_id)
            ),
        )

    # -- maintenance -------------------------------------------------------

    def close(self) -> None:
        self._conn.close()

    def __enter__(self) -> "DreamingStore":
        return self

    def __exit__(self, *exc) -> None:
        self.close()
