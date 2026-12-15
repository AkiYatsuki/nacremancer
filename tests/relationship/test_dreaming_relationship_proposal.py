"""Tests for #61: Dreaming Relationship Update Proposal delivery."""

from __future__ import annotations

import json
import sqlite3
from datetime import UTC, datetime

import pytest

from brain.memory import Memory
from brain.memory.dreaming import Dreaming, DreamingStore, ExperienceQueue
from relationship import ProposalRejected, Relationship
from relationship.models import Subject
from runtime.relationship_delivery import RelationshipProposalReceiver

OWNER = "subj_ani"
TARGET = "subj_user"
FIXED_NOW = datetime(2026, 4, 5, 6, 7, 8, tzinfo=UTC)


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


def _consolidation() -> str:
    return json.dumps({"knowledge": []}, ensure_ascii=False)


def _exploration() -> str:
    return json.dumps(
        {"associations": [], "hypotheses": [], "open_questions": []},
        ensure_ascii=False,
    )


def _relationship_proposal(**overrides) -> dict:
    payload = {
        "target_subject_id": TARGET,
        "observations": ["User invited Ani on a weekend hike."],
        "change_reasons": ["More shared plans indicate growing familiarity."],
        "revisions": ["Earlier distance may have been situational."],
        "dimension_updates": {
            "familiarity": {
                "value": 0.55,
                "confidence": 0.7,
                "evidence_ids": [],
            }
        },
        "relationship_assessments": [],
        "other_attitude_estimate": None,
        "evidence_ids": [],
        "reason": "shared weekend plan shows growing familiarity",
    }
    payload.update(overrides)
    return payload


def _proposal_response(*proposals) -> str:
    return json.dumps(
        {"relationship_proposals": list(proposals)}, ensure_ascii=False
    )


def _rows(path, sql, params=()):
    with sqlite3.connect(path) as conn:
        conn.row_factory = sqlite3.Row
        return conn.execute(sql, params).fetchall()


def _setup_world(tmp_path):
    memory_path = tmp_path / "memory.sqlite3"
    relationship_path = tmp_path / "relationship.sqlite3"
    memory = Memory(memory_path)
    evidence_ids: set[str] = set()
    relationship = Relationship(
        relationship_path,
        clock=_clock,
        evidence_exists=evidence_ids.__contains__,
    )
    relationship.upsert_subject(Subject(OWNER, "agent"))
    relationship.upsert_subject(Subject(TARGET, "human"))
    record = relationship.create_record(OWNER, TARGET)
    return memory, memory_path, relationship, relationship_path, record, evidence_ids


def _run_dreaming(memory, queue, chat, *, run_id, relationship_context):
    with Dreaming(memory, chat_fn=chat, clock=_clock) as dreaming:
        return dreaming.run_once(
            run_id=run_id, relationship_context=relationship_context
        )


def _relationship_context() -> list[dict]:
    return [
        {
            "target_subject_id": TARGET,
            "owner_id": OWNER,
            "subjective_state": {
                "familiarity": None,
                "affinity": None,
                "trust": None,
                "comfort": None,
            },
            "assessments": [],
            "other_attitude_estimate": None,
        }
    ]


def test_dreaming_generates_neutral_proposal_with_evidence_and_no_writes(
    tmp_path,
):
    memory, memory_path, relationship, rel_path, record, evidence_ids = _setup_world(
        tmp_path
    )
    try:
        existing_memory = memory.remember("User mentioned liking hiking.")
        with ExperienceQueue(memory) as queue:
            event = queue.enqueue(
                "User invited Ani on a weekend hike.",
                importance=2.0,
                source_id="src-1",
                timestamp="2026-04-01T10:00:00+00:00",
            )
            evidence_ids.update({event.id, existing_memory})
            payload = _relationship_proposal(
                dimension_updates={
                    "familiarity": {
                        "value": 0.55,
                        "confidence": 0.7,
                        "evidence_ids": [event.id],
                    }
                },
                evidence_ids=[event.id],
                source="explicit_confirmation",
            )
            chat = _FakeChat(
                _consolidation(),
                _exploration(),
                _proposal_response(payload),
            )
            before_relationship = relationship.export()
            result = _run_dreaming(
                memory,
                queue,
                chat,
                run_id="run-rel",
                relationship_context=_relationship_context(),
            )

        assert len(result.relationship_proposal_ids) == 1
        with DreamingStore(memory_path, clock=_clock) as store:
            proposals = store.list_relationship_proposals()
        assert len(proposals) == 1
        proposal = proposals[0]
        assert proposal.target_subject_id == TARGET
        assert proposal.owner_id == OWNER
        assert proposal.status == "pending"
        assert proposal.observations == ("User invited Ani on a weekend hike.",)
        assert proposal.change_reasons
        assert proposal.revisions
        assert proposal.evidence_ids == (event.id,)
        assert proposal.reason
        # The model cannot claim explicit confirmation; source is controlled.
        assert proposal.source == "model_proposal"
        assert proposal.to_relationship_proposal()["source"] == "model_proposal"

        # Dreaming never wrote Relationship storage or Memory entries.
        assert relationship.export() == before_relationship
        assert relationship.get_record(TARGET, owner_id=OWNER).history == []
        entries = _rows(
            memory_path, "SELECT id, content FROM memory_entries"
        )
        assert [(row["id"], row["content"]) for row in entries] == [
            (existing_memory, "User mentioned liking hiking.")
        ]
        # Prompt saw relationship context and events.
        assert "subj_user" in chat.calls[2]["messages"][0]["content"]
        assert "User invited Ani on a weekend hike." in chat.calls[2]["messages"][0]["content"]
    finally:
        relationship.close()
        memory.close()


def test_receiver_accepts_commits_through_relationship_runtime_only(tmp_path):
    memory, memory_path, relationship, rel_path, record, evidence_ids = _setup_world(
        tmp_path
    )
    try:
        with ExperienceQueue(memory) as queue:
            event = queue.enqueue(
                "User invited Ani on a weekend hike.",
                importance=2.0,
                source_id="src-1",
            )
            evidence_ids.add(event.id)
            payload = _relationship_proposal(
                dimension_updates={
                    "familiarity": {
                        "value": 0.55,
                        "confidence": 0.7,
                        "evidence_ids": [event.id],
                    }
                },
                evidence_ids=[event.id],
            )
            chat = _FakeChat(
                _consolidation(),
                _exploration(),
                _proposal_response(payload),
            )
            result = _run_dreaming(
                memory,
                queue,
                chat,
                run_id="run-accept",
                relationship_context=_relationship_context(),
            )
            proposal_id = result.relationship_proposal_ids[0]

            with DreamingStore(memory_path, clock=_clock) as store:
                receiver = RelationshipProposalReceiver(relationship, store)
                assert receiver.list(status="pending")
                proposal_result = receiver.accept(proposal_id)
                accepted = store.get_relationship_proposal(proposal_id)

        assert proposal_result.changed_fields == ("familiarity",)
        assert proposal_result.history_recorded is True
        assert accepted.status == "accepted"
        loaded = relationship.get_record(TARGET, owner_id=OWNER)
        assert loaded.subjective_state.familiarity == pytest.approx(0.55)
        history = relationship.get_history(record.id)
        assert len(history) == 1
        assert history[0].source == "model_proposal"
        assert history[0].evidence_ids == (event.id,)
        assert history[0].reason

        # Proposal outcome is never written back into Memory entries.
        assert _rows(memory_path, "SELECT id FROM memory_entries") == []
        assert _rows(memory_path, "SELECT id FROM memory_versions") == []
        assert _rows(memory_path, "SELECT id FROM evidence") == []
        # Separate stores/databases: relationship file has no memory tables.
        tables = {
            row["name"]
            for row in _rows(
                rel_path, "SELECT name FROM sqlite_master WHERE type = 'table'"
            )
        }
        assert "memory_entries" not in tables
    finally:
        relationship.close()
        memory.close()


def test_receiver_stage_reject_and_independent_commit(tmp_path):
    memory, memory_path, relationship, _, record, evidence_ids = _setup_world(
        tmp_path
    )
    try:
        with ExperienceQueue(memory) as queue:
            event = queue.enqueue(
                "User shared a personal story.",
                importance=2.0,
                source_id="src-1",
            )
            evidence_ids.add(event.id)
            first = _relationship_proposal(
                observations=["User shared a personal story."],
                dimension_updates={
                    "trust": {
                        "value": 0.6,
                        "confidence": 0.7,
                        "evidence_ids": [event.id],
                    }
                },
                evidence_ids=[event.id],
                reason="personal disclosure increases trust",
            )
            second = _relationship_proposal(
                observations=["User shared a personal story."],
                dimension_updates={
                    "comfort": {
                        "value": 0.5,
                        "confidence": 0.7,
                        "evidence_ids": [event.id],
                    }
                },
                evidence_ids=[event.id],
                reason="personal disclosure increases comfort",
            )
            chat = _FakeChat(
                _consolidation(),
                _exploration(),
                _proposal_response(first, second),
            )
            result = _run_dreaming(
                memory,
                queue,
                chat,
                run_id="run-stage-reject",
                relationship_context=_relationship_context(),
            )
            first_id, second_id = result.relationship_proposal_ids
            before = relationship.export()
            with DreamingStore(memory_path, clock=_clock) as store:
                receiver = RelationshipProposalReceiver(relationship, store)
                staged = receiver.stage(first_id)
                assert staged.status == "staged"
                rejected = receiver.reject(second_id, reason="not enough evidence")
                assert rejected.status == "rejected"
                assert rejected.decision_reason == "not enough evidence"
                assert relationship.export() == before

                # A staged proposal can still be independently committed.
                receiver.accept(first_id)
        loaded = relationship.get_record(TARGET, owner_id=OWNER)
        assert loaded.subjective_state.trust == pytest.approx(0.6)
        assert loaded.subjective_state.comfort is None
        history = relationship.get_history(record.id)
        assert len(history) == 1
        assert history[0].reason == "personal disclosure increases trust"
    finally:
        relationship.close()
        memory.close()


def test_validation_rejection_returns_all_reasons_and_leaves_state_untouched(
    tmp_path,
):
    memory, memory_path, relationship, _, record, evidence_ids = _setup_world(
        tmp_path
    )
    try:
        with ExperienceQueue(memory) as queue:
            event = queue.enqueue(
                "User cancelled plans.",
                importance=1.0,
                source_id="src-1",
            )
            # The id is valid in the Dreaming snapshot, but the Relationship
            # Runtime resolver will not know it.
            evidence_ids.clear()
            payload = _relationship_proposal(
                dimension_updates={
                    "trust": {
                        "value": 1.5,
                        "confidence": 0.7,
                        "evidence_ids": [event.id],
                    },
                    "bogus": {"value": 0.4},
                },
                relationship_assessments=[
                    {
                        "type_id": "enemy",
                        "status": "active",
                        "basis": "behavioral_inference",
                    }
                ],
                evidence_ids=[event.id],
            )
            chat = _FakeChat(
                _consolidation(),
                _exploration(),
                _proposal_response(payload),
            )
            result = _run_dreaming(
                memory,
                queue,
                chat,
                run_id="run-invalid",
                relationship_context=_relationship_context(),
            )
        proposal_id = result.relationship_proposal_ids[0]
        before = relationship.export()
        with DreamingStore(memory_path, clock=_clock) as store:
            receiver = RelationshipProposalReceiver(relationship, store)
            with pytest.raises(ProposalRejected) as exc:
                receiver.accept(proposal_id)
            proposal = store.get_relationship_proposal(proposal_id)

        reasons = exc.value.reasons
        assert len(reasons) >= 3
        assert any("unknown subjective dimension" in reason for reason in reasons)
        assert any("trust" in reason for reason in reasons)
        assert any("evidence id" in reason for reason in reasons)
        assert any("unknown relationship type" in reason for reason in reasons)
        assert relationship.export() == before
        assert proposal.status == "rejected"
        assert "; ".join(reasons) == proposal.decision_reason
    finally:
        relationship.close()
        memory.close()
