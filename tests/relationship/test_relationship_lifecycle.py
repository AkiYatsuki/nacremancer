"""Acceptance tests for issue #30: dormancy + session-boundary cadence.

Covers RELATIONSHIP.md §6 (lifecycle rules) and §8.2 (update cadence). Every
test asserts that subjective dimensions stay byte-identical: time passing
never decays familiarity, affinity, trust, or comfort.
"""

from datetime import UTC, datetime, timedelta

import pytest

from nacremancer.relationship import (
    DEFAULT_DORMANT_AFTER_SECONDS,
    DormancyConfig,
    Relationship,
    boundary_changes,
    dormancy_candidates,
    last_meaningful_activity,
    wake_candidates,
)
from nacremancer.relationship.models import (
    RelationshipAssessment,
    RelationshipChange,
    RelationshipRecord,
    Subject,
    SubjectiveState,
)

OWNER = "ani"
TARGET = "alice"
OTHER = "bob"

NOW = datetime(2026, 1, 2, 3, 4, 5, tzinfo=UTC)
DIMENSIONS = SubjectiveState(familiarity=0.5, affinity=0.2, trust=0.7, comfort=0.6)


def _iso(moment: datetime) -> str:
    return moment.astimezone(UTC).isoformat()


def _ago(*, days: float = 0, seconds: float = 0) -> str:
    return _iso(NOW - timedelta(days=days, seconds=seconds))


def _active(type_id: str, assessed_at: str | None) -> RelationshipAssessment:
    return RelationshipAssessment(
        type_id=type_id,
        status="active",
        basis="behavioral_inference",
        confidence=0.8,
        assessed_at=assessed_at,
    )


def _status(
    type_id: str, status: str, assessed_at: str | None
) -> RelationshipAssessment:
    return RelationshipAssessment(
        type_id=type_id,
        status=status,
        basis="behavioral_inference",
        assessed_at=assessed_at,
    )


@pytest.fixture
def world(tmp_path):
    path = tmp_path / "persons"
    with Relationship(path, clock=lambda: NOW) as relationship:
        relationship.upsert_subject(Subject(OWNER, "agent"))
        relationship.upsert_subject(Subject(TARGET, "human"))
        relationship.upsert_subject(Subject(OTHER, "human"))
        record = relationship.create_record(OWNER, TARGET)
        relationship.save_subjective_state(record.id, DIMENSIONS)
        yield relationship, record


def _record(relationship: Relationship) -> RelationshipRecord:
    loaded = relationship.get_record(TARGET, OWNER)
    assert loaded is not None
    return loaded


def _by_type(record: RelationshipRecord) -> dict[str, RelationshipAssessment]:
    return {assessment.type_id: assessment for assessment in record.assessments}


# -- 1. inactivity -> dormant, never ended, no decay ------------------------


def test_stale_active_becomes_dormant_without_decay(world):
    relationship, _ = world
    record = _record(relationship)
    relationship.upsert_assessment(record.id, _active("friend", _ago(days=40)))
    relationship.upsert_assessment(record.id, _active("romantic_partner", _ago(days=1)))

    results = relationship.on_session_boundary(
        TARGET, owner_id=OWNER, now=NOW, interacted=False
    )

    reloaded = _record(relationship)
    assessments = _by_type(reloaded)
    assert assessments["friend"].status == "dormant"
    assert assessments["friend"].status != "ended"
    assert assessments["romantic_partner"].status == "active"
    assert reloaded.subjective_state == DIMENSIONS

    history = relationship.get_history(record.id)
    assert len(history) == 1
    assert history[0].source == "session_boundary"
    assert history[0].changes == {
        "friend": {"status": {"previous": "active", "new": "dormant"}}
    }
    assert results[0].history_recorded is True
    assert results[0].changed_fields == ("friend",)


# -- 2. within threshold stays active ---------------------------------------


def test_recent_active_stays_active(world):
    relationship, _ = world
    record = _record(relationship)
    relationship.upsert_assessment(record.id, _active("friend", _ago(days=10)))

    results = relationship.on_session_boundary(
        TARGET, owner_id=OWNER, now=NOW, interacted=False
    )

    assert _by_type(_record(relationship))["friend"].status == "active"
    assert relationship.get_history(record.id) == []
    assert results[0].history_recorded is False
    assert results[0].changed_fields == ()


# -- 3. resumed interaction wakes dormant types only ------------------------


def test_resumed_interaction_wakes_dormant_only(world):
    relationship, _ = world
    record = _record(relationship)
    relationship.upsert_assessment(
        record.id, _status("friend", "dormant", _ago(days=40))
    )
    relationship.upsert_assessment(record.id, _active("romantic_partner", _ago(days=1)))

    results = relationship.on_session_boundary(
        TARGET, owner_id=OWNER, now=NOW, interacted=True
    )

    reloaded = _record(relationship)
    assessments = _by_type(reloaded)
    assert assessments["friend"].status == "active"
    assert assessments["friend"].assessed_at == _iso(NOW)
    assert assessments["romantic_partner"].status == "active"
    assert assessments["romantic_partner"].assessed_at == _ago(days=1)
    assert reloaded.subjective_state == DIMENSIONS

    history = relationship.get_history(record.id)
    assert len(history) == 1
    assert history[0].changes == {
        "friend": {"status": {"previous": "dormant", "new": "active"}}
    }
    assert results[0].changed_fields == ("friend",)


# -- 4. idempotent boundary calls -------------------------------------------


def test_repeated_boundary_adds_no_duplicate_history(world):
    relationship, _ = world
    record = _record(relationship)
    relationship.upsert_assessment(record.id, _active("friend", _ago(days=40)))

    first = relationship.on_session_boundary(
        TARGET, owner_id=OWNER, now=NOW, interacted=False
    )
    second = relationship.on_session_boundary(
        TARGET, owner_id=OWNER, now=NOW, interacted=False
    )
    assert first[0].history_recorded is True
    assert second[0].history_recorded is False
    assert len(relationship.get_history(record.id)) == 1

    wake = relationship.on_session_boundary(
        TARGET, owner_id=OWNER, now=NOW, interacted=True
    )
    wake_again = relationship.on_session_boundary(
        TARGET, owner_id=OWNER, now=NOW, interacted=True
    )
    assert wake[0].history_recorded is True
    assert wake_again[0].history_recorded is False
    assert len(relationship.get_history(record.id)) == 2
    assert _by_type(_record(relationship))["friend"].status == "active"


# -- 5. threshold is configuration, not a universal constant ----------------


def test_threshold_is_configurable(world):
    relationship, _ = world
    record = _record(relationship)
    relationship.upsert_assessment(record.id, _active("friend", _ago(days=40)))

    relationship.on_session_boundary(
        TARGET,
        owner_id=OWNER,
        now=NOW,
        interacted=False,
        dormant_after_seconds=365 * 24 * 60 * 60,
    )
    assert _by_type(_record(relationship))["friend"].status == "active"
    assert relationship.get_history(record.id) == []

    relationship.on_session_boundary(
        TARGET,
        owner_id=OWNER,
        now=NOW,
        interacted=False,
        dormant_after_seconds=24 * 60 * 60,
    )
    assert _by_type(_record(relationship))["friend"].status == "dormant"
    assert len(relationship.get_history(record.id)) == 1


def test_constructor_accepts_threshold_override(tmp_path):
    with Relationship(
        tmp_path / "override_persons", dormant_after_seconds=123
    ) as relationship:
        assert relationship.dormancy_config == DormancyConfig(123)
        assert DEFAULT_DORMANT_AFTER_SECONDS == 30 * 24 * 60 * 60

    with pytest.raises(ValueError):
        DormancyConfig(0)
    with pytest.raises(ValueError):
        DormancyConfig(float("inf"))
    with pytest.raises(ValueError):
        DormancyConfig(float("nan"))
    with pytest.raises(TypeError):
        DormancyConfig(True)


# -- 6. candidate / ended are never moved to dormant ------------------------


def test_candidate_and_ended_are_never_dormant(world):
    relationship, _ = world
    record = _record(relationship)
    relationship.upsert_assessment(
        record.id, _status("candidate_type", "candidate", _ago(days=100))
    )
    # ``romantic_partner`` is a registered type; ended is terminal.
    relationship.upsert_assessment(
        record.id, _status("romantic_partner", "ended", _ago(days=100))
    )

    candidates = dormancy_candidates(
        _record(relationship), now=NOW, config=DormancyConfig()
    )
    assert candidates == ()

    results = relationship.on_session_boundary(
        TARGET, owner_id=OWNER, now=NOW, interacted=False
    )
    assessments = _by_type(_record(relationship))
    assert assessments["candidate_type"].status == "candidate"
    assert assessments["romantic_partner"].status == "ended"
    assert relationship.get_history(record.id) == []
    assert results[0].history_recorded is False


# -- 7. unknown targets are skipped, never created --------------------------


def test_unknown_target_is_skipped_without_creating_a_record(world):
    relationship, _ = world
    before = relationship.list_records()

    results = relationship.on_session_boundary(
        ["ghost"], owner_id=OWNER, now=NOW, interacted=False
    )

    assert results == []
    assert relationship.get_record("ghost", OWNER) is None
    assert relationship.list_records() == before


# -- 8. the boundary hook is the only cadence point -------------------------


def test_no_history_grows_without_an_explicit_boundary(world):
    relationship, _ = world
    record = _record(relationship)
    relationship.upsert_assessment(record.id, _active("friend", _ago(days=40)))

    # Reading a record is not a cadence event; nothing may be written.
    for _ in range(5):
        relationship.get_record(TARGET, OWNER)
        relationship.get_subject(TARGET)
    assert relationship.get_history(record.id) == []
    assert _by_type(_record(relationship))["friend"].status == "active"

    # There is no per-message hook to call by accident.
    for name in ("on_message", "record_message", "process_message"):
        assert not hasattr(relationship, name)

    relationship.on_session_boundary(TARGET, owner_id=OWNER, now=NOW, interacted=False)
    assert len(relationship.get_history(record.id)) == 1


# -- pure helpers -----------------------------------------------------------


def test_last_meaningful_activity_ignores_missing_and_invalid_entries():
    record = RelationshipRecord(
        id="r1",
        owner_id=OWNER,
        target_subject_id=TARGET,
        created_at=_ago(days=5),
        assessments=[
            RelationshipAssessment(
                type_id="friend",
                status="active",
                basis="behavioral_inference",
                assessed_at=None,
            ),
            RelationshipAssessment(
                type_id="other",
                status="active",
                basis="behavioral_inference",
                assessed_at="not-a-timestamp",
            ),
        ],
        history=[
            RelationshipChange(
                changed_at=_ago(days=1),
                changes={},
                evidence_ids=(),
                source="test",
            )
        ],
    )
    assert last_meaningful_activity(record) == NOW - timedelta(days=1)


def test_boundary_changes_is_pure_and_reports_pairs():
    record = RelationshipRecord(
        id="r2",
        owner_id=OWNER,
        target_subject_id=TARGET,
        created_at=_ago(days=40),
        assessments=[
            _active("friend", _ago(days=40)),
            _status("romantic_partner", "dormant", _ago(days=40)),
        ],
    )
    assert len(wake_candidates(record)) == 1
    pairs = boundary_changes(record, now=NOW, config=DormancyConfig(), interacted=False)
    assert [pair[0].type_id for pair in pairs] == ["friend"]
    previous, new, fragment = pairs[0]
    assert previous.status == "active"
    assert new.status == "dormant"
    assert new.basis == previous.basis
    assert fragment == {"status": {"previous": "active", "new": "dormant"}}
    # The input record is untouched.
    assert _by_type(record)["friend"].status == "active"
