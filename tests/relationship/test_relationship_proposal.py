"""Acceptance tests for issue #29: proposal validation + partial commit.

Covers RELATIONSHIP.md §8.3 (partial updates), §8.4 (validation), §9
(history), and §10 (contradictory evidence/revision). Every rejection test
asserts that persisted state is byte-for-byte unchanged.
"""

from datetime import UTC, datetime

import pytest

from nacremancer.relationship import (
    ProposalRejected,
    ProposalResult,
    Relationship,
    normalize_proposal,
)
from nacremancer.relationship.models import Subject
from nacremancer.relationship.profile_store import ProfileStore
from nacremancer.relationship.proposal import PROPOSAL_FIELDS, RelationshipProposal
from nacremancer.legacy.relationship_store import Store

OWNER = "ani"
TARGET = "alice"

FIXED_NOW = datetime(2026, 1, 2, 3, 4, 5, tzinfo=UTC)
EVIDENCE = {"e1", "e2", "e3", "affirm_owner", "affirm_target", "decline"}


def _clock() -> datetime:
    return FIXED_NOW


@pytest.fixture
def world(tmp_path):
    path = tmp_path / "persons"
    existing = set(EVIDENCE)
    with Relationship(path, clock=_clock, evidence_exists=existing.__contains__) as r:
        r.upsert_subject(Subject(OWNER, "agent"))
        r.upsert_subject(Subject(TARGET, "human"))
        record = r.create_record(OWNER, TARGET)
        yield r, record, existing


def _apply(r: Relationship, proposal):
    return r.apply_proposal(TARGET, proposal, owner_id=OWNER)


def _romantic_active(*confirmations):
    return {
        "type_id": "romantic_partner",
        "status": "active",
        "basis": "mutual_explicit_confirmation",
        "confidence": 0.9,
        "evidence_ids": ["e3"],
        "confirmations": list(confirmations),
    }


# -- 1. partial dimension update + one history row ---------------------------


def test_partial_dimension_update_only_touches_supplied_dimensions(world):
    r, record, _ = world

    result = _apply(
        r,
        {
            "dimension_updates": {
                "trust": {
                    "value": 0.72,
                    "confidence": 0.78,
                    "evidence_ids": ["e1"],
                }
            },
            "reason": "Alice followed through on a commitment.",
        },
    )

    assert isinstance(result, ProposalResult)
    assert result.changed_fields == ("trust",)
    assert result.history_recorded is True
    assert result.changes["trust"] == {"previous": None, "new": 0.72}

    loaded = r.get_record(TARGET, owner_id=OWNER)
    assert loaded is not None
    assert loaded.subjective_state.trust == 0.72
    for dimension in ("familiarity", "affinity", "comfort"):
        assert getattr(loaded.subjective_state, dimension) is None

    history = r.get_history(record.id)
    assert len(history) == 1
    row = history[0]
    assert row.changes["trust"]["previous"] is None
    assert row.changes["trust"]["new"] == 0.72
    assert "e1" in row.evidence_ids
    assert row.source == "model_proposal"
    assert row.reason == "Alice followed through on a commitment."


# -- 2. multiple assessments updated independently ---------------------------


def test_multiple_assessments_commit_in_one_proposal(world):
    r, record, _ = world

    result = _apply(
        r,
        {
            "relationship_assessments": [
                {
                    "type_id": "friend",
                    "status": "active",
                    "basis": "behavioral_inference",
                    "confidence": 0.8,
                    "evidence_ids": ["e1"],
                },
                {
                    "type_id": "romantic_partner",
                    "status": "candidate",
                    "basis": "mutual_explicit_confirmation",
                    "confidence": 0.4,
                    "evidence_ids": ["e2"],
                },
            ],
            "evidence_ids": ["e1", "e2"],
        },
    )

    assert set(result.changed_fields) == {"friend", "romantic_partner"}
    assert len(r.get_history(record.id)) == 1

    loaded = r.get_record(TARGET, owner_id=OWNER)
    assert loaded is not None
    by_type = {a.type_id: a for a in loaded.assessments}
    assert by_type["friend"].status == "active"
    assert by_type["friend"].evidence_ids == ("e1",)
    assert by_type["romantic_partner"].status == "candidate"


# -- 3. romantic active without mutual confirmation is rejected --------------


def test_romantic_partner_active_without_mutual_confirmation_is_rejected(world):
    r, _, _ = world
    before = r.export()

    with pytest.raises(ProposalRejected) as exc:
        _apply(r, {"relationship_assessments": [_romantic_active()]})

    assert any("mutual" in reason.lower() for reason in exc.value.reasons)
    assert r.export() == before


# -- 4. romantic active with owner + target affirmations is accepted ---------


def test_romantic_partner_active_with_owner_and_target_affirmations(world):
    r, record, _ = world

    result = _apply(
        r,
        {
            "relationship_assessments": [
                _romantic_active(
                    {
                        "party_id": OWNER,
                        "evidence_id": "affirm_owner",
                        "intent": "affirm",
                    },
                    {
                        "party_id": TARGET,
                        "evidence_id": "affirm_target",
                        "intent": "affirm",
                    },
                )
            ],
            "evidence_ids": ["e3", "affirm_owner", "affirm_target"],
        },
    )

    assert result.history_recorded is True
    assert len(r.get_history(record.id)) == 1

    loaded = r.get_record(TARGET, owner_id=OWNER)
    assert loaded is not None
    assessment = {a.type_id: a for a in loaded.assessments}["romantic_partner"]
    assert assessment.status == "active"
    assert {c.party_id for c in assessment.confirmations} == {OWNER, TARGET}


# -- 5. invalid proposals reject as a whole, state unchanged -----------------


@pytest.mark.parametrize(
    "proposal",
    [
        {
            "relationship_assessments": [
                {
                    "type_id": "enemy",
                    "status": "candidate",
                    "basis": "behavioral_inference",
                }
            ]
        },
        {"dimension_updates": {"trust": 1.5}},
        {"dimension_updates": {"trust": {"value": 0.5, "evidence_ids": ["ghost"]}}},
        {
            "relationship_assessments": [
                {
                    "type_id": "friend",
                    "status": "dormant",
                    "basis": "behavioral_inference",
                }
            ]
        },
        {"bogus": "value"},
    ],
    ids=[
        "unknown-type-id",
        "out-of-range-value",
        "missing-evidence-id",
        "invalid-lifecycle-transition",
        "malformed-top-level-key",
    ],
)
def test_invalid_proposals_are_rejected_without_changing_state(world, proposal):
    r, _, _ = world
    before = r.export()

    with pytest.raises(ProposalRejected):
        _apply(r, proposal)

    assert r.export() == before


# -- 6. validation happens fully before any write ----------------------------


def test_invalid_assessment_prevents_dimension_write(world):
    r, _, _ = world
    before = r.export()

    with pytest.raises(ProposalRejected):
        _apply(
            r,
            {
                "dimension_updates": {"trust": 0.5},
                "relationship_assessments": [
                    {
                        "type_id": "friend",
                        "status": "active",
                        "basis": "not_a_formation_policy",
                    }
                ],
            },
        )

    loaded = r.get_record(TARGET, owner_id=OWNER)
    assert loaded is not None
    assert loaded.subjective_state.trust is None
    assert r.export() == before


# -- 7. contradictory evidence revises without erasing history ---------------


def test_contradictory_evidence_revises_current_estimate_and_keeps_history(world):
    r, record, _ = world

    _apply(
        r,
        {
            "other_attitude_estimate": {
                "estimate": "positive",
                "confidence": 0.8,
                "evidence_ids": ["e1"],
            }
        },
    )
    _apply(
        r,
        {
            "other_attitude_estimate": {
                "estimate": "negative",
                "confidence": 0.3,
                "evidence_ids": ["e2"],
            }
        },
    )

    loaded = r.get_record(TARGET, owner_id=OWNER)
    assert loaded is not None
    assert loaded.other_attitude_estimate.estimate == "negative"
    assert loaded.other_attitude_estimate.confidence == 0.3

    history = r.get_history(record.id)
    assert len(history) == 2
    first = history[0].changes["other_attitude_estimate"]
    assert first["previous"] is None
    assert first["new"]["estimate"] == "positive"
    assert history[0].evidence_ids == ("e1",)

    second = history[1].changes["other_attitude_estimate"]
    assert second["previous"]["estimate"] == "positive"
    assert second["previous"]["evidence_ids"] == ["e1"]
    assert second["new"]["estimate"] == "negative"

    # An explicit empty evidence list forces unknown/None; the prior value is
    # still retained in the new history row.
    _apply(
        r,
        {
            "other_attitude_estimate": {
                "estimate": "positive",
                "evidence_ids": [],
            }
        },
    )
    loaded = r.get_record(TARGET, owner_id=OWNER)
    assert loaded is not None
    assert loaded.other_attitude_estimate.estimate == "unknown"
    assert loaded.other_attitude_estimate.confidence is None

    third = r.get_history(record.id)[2].changes["other_attitude_estimate"]
    assert third["previous"]["estimate"] == "negative"
    assert third["new"]["estimate"] == "unknown"


# -- 8. no-op proposals write no history -------------------------------------


def test_noop_proposal_writes_no_history(world):
    r, record, _ = world
    proposal = {
        "dimension_updates": {
            "trust": {"value": 0.5, "confidence": 0.5, "evidence_ids": ["e1"]}
        }
    }

    _apply(r, proposal)
    count = len(r.get_history(record.id))

    result = _apply(r, proposal)

    assert result.changed_fields == ()
    assert result.changes == {}
    assert result.history_recorded is False
    assert len(r.get_history(record.id)) == count


def test_noop_assessment_proposal_writes_no_history(world):
    r, record, _ = world
    proposal = {
        "relationship_assessments": [
            {
                "type_id": "friend",
                "status": "candidate",
                "basis": "behavioral_inference",
                "confidence": 0.2,
                "evidence_ids": ["e2"],
            }
        ]
    }

    _apply(r, proposal)
    count = len(r.get_history(record.id))

    result = _apply(r, proposal)

    assert result.history_recorded is False
    assert len(r.get_history(record.id)) == count


# -- 9. normalize rejects malformed input ------------------------------------


@pytest.mark.parametrize(
    "raw",
    [
        ["not", "a", "mapping"],
        "a proposal",
        {"dimension_updates": ["trust"]},
        {"relationship_assessments": "friend"},
        {"evidence_ids": "e1"},
        {"other_attitude_estimate": "positive"},
        {"reason": 1},
        {"source": "model"},
    ],
    ids=[
        "list",
        "string",
        "dimension-updates-wrong-type",
        "assessments-wrong-type",
        "evidence-ids-wrong-type",
        "attitude-wrong-type",
        "reason-wrong-type",
        "uncontrolled-source",
    ],
)
def test_normalize_rejects_non_mapping_and_wrong_types(raw):
    with pytest.raises(ProposalRejected):
        normalize_proposal(raw)


def test_normalize_defaults_and_accepts_dataclass():
    normalized = normalize_proposal(
        RelationshipProposal(dimension_updates={"trust": 0.1})
    )
    assert set(normalized) == set(PROPOSAL_FIELDS)
    assert normalized == {
        "dimension_updates": {"trust": 0.1},
        "relationship_assessments": [],
        "other_attitude_estimate": None,
        "evidence_ids": [],
        "reason": None,
        "source": "model_proposal",
    }


# -- 10. proposals never create subjects or records -------------------------


def test_proposal_for_target_without_record_is_rejected_and_does_not_create(world):
    r, _, _ = world
    r.upsert_subject(Subject("bob", "human"))
    before = r.list_records()

    with pytest.raises(ProposalRejected) as exc:
        r.apply_proposal(
            "bob",
            {"dimension_updates": {"trust": 0.5}},
            owner_id=OWNER,
        )

    assert "no relationship record" in str(exc.value).lower()
    assert r.get_record("bob", owner_id=OWNER) is None
    assert r.list_records() == before


# -- extra: a failure mid-commit rolls every write back ----------------------


def test_commit_failure_rolls_back_dimension_and_assessment(world, monkeypatch):
    r, _, _ = world
    before = r.export()

    def broken_upsert(self, record_id, assessment):
        raise RuntimeError("simulated write failure")

    monkeypatch.setattr(ProfileStore, "upsert_assessment", broken_upsert)

    with pytest.raises(RuntimeError):
        _apply(
            r,
            {
                "dimension_updates": {"trust": 0.4},
                "relationship_assessments": [
                    {
                        "type_id": "friend",
                        "status": "candidate",
                        "basis": "behavioral_inference",
                        "evidence_ids": ["e1"],
                    }
                ],
            },
        )

    assert r.export() == before
