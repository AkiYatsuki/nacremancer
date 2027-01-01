"""Acceptance tests for subjects + relationship-record storage.

Uses a temporary Person Profile directory and no real ``Memory``;
``evidence_exists`` is never called by this slice.
"""

import sqlite3
from datetime import UTC, datetime

import pytest

from nacremancer.relationship import Relationship
from nacremancer.relationship.models import (
    AttitudeEstimate,
    ChannelIdentity,
    PartyConfirmation,
    RelationshipAssessment,
    RelationshipChange,
    Subject,
    SubjectiveState,
)
from nacremancer.legacy.relationship_store import SCHEMA_VERSION, Store

FIXED_NOW = datetime(2026, 1, 2, 3, 4, 5, tzinfo=UTC)


def _clock() -> datetime:
    return FIXED_NOW


@pytest.fixture
def db(tmp_path):
    return tmp_path / "persons"


def _seed(r: Relationship) -> None:
    r.upsert_subject(
        Subject(id="ani", kind="agent", aliases=[ChannelIdentity("core", "ani")])
    )
    r.upsert_subject(
        Subject(
            id="subj_alice",
            kind="human",
            aliases=[
                ChannelIdentity("qq", "qq-alice"),
                ChannelIdentity("voice", "voice-alice"),
            ],
        )
    )


# -- subjects (§7) --------------------------------------------------------


def test_read_only_missing_dir_is_not_created(tmp_path):
    path = tmp_path / "nested" / "persons"
    with Relationship(path, read_only=True) as read_only:
        assert read_only.list_records() == []
    assert not path.parent.exists()


def test_read_only_existing_dir_reads_without_writing(db):
    writable = Relationship(db, clock=_clock)
    _seed(writable)
    writable.create_record("ani", "subj_alice")
    writable.close()
    before = (db / "subj_alice.md").read_bytes()

    read_only = Relationship(db, clock=_clock, read_only=True)
    try:
        assert read_only.get_subject("subj_alice") is not None
        assert read_only.get_record("subj_alice", owner_id="ani") is not None
        with pytest.raises(PermissionError):
            read_only.upsert_subject(
                Subject(
                    id="subj_alice",
                    kind="human",
                    aliases=[ChannelIdentity("qq", "changed")],
                )
            )
    finally:
        read_only.close()
    assert (db / "subj_alice.md").read_bytes() == before


def test_subject_with_two_aliases_round_trips(db):
    alice = Subject(
        id="subj_alice",
        kind="human",
        aliases=[
            ChannelIdentity(platform="qq", external_id="qq-alice"),
            ChannelIdentity(platform="voice", external_id="voice-alice"),
        ],
    )
    with Relationship(db) as r:
        r.upsert_subject(Subject(id="ani", kind="agent"))
        r.upsert_subject(alice)
        r.create_record("ani", "subj_alice")
        assert r.get_subject("subj_alice") == alice
        assert r.find_subject_by_alias("voice", "voice-alice") == alice

    with Relationship(db) as r:
        loaded = r.get_subject("subj_alice")
        assert loaded is not None
        assert {a.platform for a in loaded.aliases} == {"qq", "voice"}
        found = r.find_subject_by_alias("qq", "qq-alice")
        assert found is not None and found.id == "subj_alice"
        assert r.find_subject_by_alias("qq", "unknown") is None


def test_display_name_only_does_not_merge_subjects(db):
    # Two subjects whose external ids happen to look like the same display
    # name; resolution is platform-qualified, so they stay separate.
    first = Subject("subj_alice_a", "human", [ChannelIdentity("qq", "Alice")])
    second = Subject("subj_alice_b", "human", [ChannelIdentity("voice", "Alice")])
    with Relationship(db) as r:
        r.upsert_subject(first)
        r.upsert_subject(second)

        by_qq = r.find_subject_by_alias("qq", "Alice")
        by_voice = r.find_subject_by_alias("voice", "Alice")
        loaded_first = r.get_subject("subj_alice_a")
        loaded_second = r.get_subject("subj_alice_b")

        assert by_qq is not None and by_qq.id == "subj_alice_a"
        assert by_voice is not None and by_voice.id == "subj_alice_b"
        assert loaded_first is not None and loaded_second is not None
        assert loaded_first != loaded_second
        assert len(loaded_first.aliases) == 1


def test_alias_owned_by_another_subject_is_rejected(db):
    with Relationship(db) as r:
        r.upsert_subject(Subject("a", "human", [ChannelIdentity("qq", "shared")]))
        with pytest.raises(ValueError):
            r.upsert_subject(Subject("b", "human", [ChannelIdentity("qq", "shared")]))
        with pytest.raises(ValueError):
            r.add_alias("b", ChannelIdentity("qq", "shared"))

        assert r.get_subject("b") is None
        owner = r.find_subject_by_alias("qq", "shared")
        assert owner is not None and owner.id == "a"


def test_human_and_agent_subjects_persist_identically(db):
    human = Subject("subj_h", "human", [ChannelIdentity("qq", "h1")])
    agent = Subject("subj_a", "agent", [ChannelIdentity("matrix", "a1")])
    with Relationship(db) as r:
        r.upsert_subject(human)
        r.upsert_subject(agent)
        r.create_record("subj_a", "subj_h")

    with Relationship(db) as r:
        loaded_human = r.get_subject("subj_h")
        loaded_agent = r.get_subject("subj_a")
        assert loaded_human == human
        assert loaded_human is not None and loaded_human.kind == "human"
        assert loaded_agent is not None and loaded_agent.kind == "agent"


def test_invalid_subject_kind_is_rejected(db):
    with Relationship(db) as r, pytest.raises(ValueError):
        r.upsert_subject(Subject("x", "robot", []))


# -- records (§8.1, §11) --------------------------------------------------


def test_create_record_persists_and_reloads(db):
    with Relationship(db) as r:
        _seed(r)
        record = r.create_record("ani", "subj_alice")

        assert record.owner_id == "ani"
        assert record.target_subject_id == "subj_alice"
        assert record.created_at
        assert record.subjective_state == SubjectiveState()
        assert record.assessments == []
        assert record.other_attitude_estimate is None
        assert record.history == []
        stored = r.get_record("subj_alice", owner_id="ani")
        assert stored is not None and stored.id == record.id

    with Relationship(db) as r:
        loaded = r.get_record("subj_alice", owner_id="ani")

    assert loaded is not None
    assert loaded.id == record.id
    assert loaded.created_at == record.created_at
    assert loaded.subjective_state == SubjectiveState()


def test_one_record_per_owner_target(db):
    with Relationship(db) as r:
        _seed(r)
        first = r.create_record("ani", "subj_alice")
        second = r.create_record("ani", "subj_alice")

        assert first.id == second.id
        assert len(r.list_records(owner_id="ani")) == 1
        assert len(r.list_records()) == 1
        stored = r.get_record("subj_alice")
        assert stored is not None and stored.id == first.id


def test_create_record_requires_both_subjects(db):
    with Relationship(db) as r:
        _seed(r)
        with pytest.raises(ValueError):
            r.create_record("ani", "subj_missing")
        with pytest.raises(ValueError):
            r.create_record("missing_owner", "subj_alice")
        assert r.list_records() == []


def test_multiple_assessments_coexist_for_one_target(db):
    with Relationship(db) as r:
        _seed(r)
        record = r.create_record("ani", "subj_alice")
        r.upsert_assessment(
            record.id,
            RelationshipAssessment(
                type_id="friend",
                status="active",
                basis="behavioral_inference",
                confidence=0.8,
                evidence_ids=("event_1",),
                assessed_at=record.created_at,
            ),
        )
        r.upsert_assessment(
            record.id,
            RelationshipAssessment(
                type_id="romantic_partner",
                status="candidate",
                basis="mutual_explicit_confirmation",
                evidence_ids=("event_2",),
                confirmations=(
                    PartyConfirmation(
                        party_id="ani",
                        evidence_id="event_2",
                        intent="affirm",
                        recorded_at=record.created_at,
                    ),
                ),
                assessed_at=record.created_at,
            ),
        )

        loaded = r.get_record("subj_alice", owner_id="ani")
        assert loaded is not None
        assert {a.type_id for a in loaded.assessments} == {
            "friend",
            "romantic_partner",
        }

    with Relationship(db) as r:
        reloaded = r.get_record("subj_alice", owner_id="ani")
        assert reloaded is not None
        loaded = {a.type_id: a for a in reloaded.assessments}

    assert loaded["friend"].status == "active"
    assert loaded["friend"].evidence_ids == ("event_1",)
    assert loaded["romantic_partner"].status == "candidate"
    assert loaded["romantic_partner"].confirmations[0].intent == "affirm"


def test_subjective_state_and_attitude_round_trip(db):
    state = SubjectiveState(familiarity=0.0, affinity=None, trust=0.6, comfort=None)
    attitude = AttitudeEstimate(
        estimate="uncertain",
        confidence=0.3,
        evidence_ids=("event_9",),
        assessed_at=FIXED_NOW.isoformat(),
    )
    with Relationship(db) as r:
        _seed(r)
        record = r.create_record("ani", "subj_alice")
        r.save_subjective_state(record.id, state)
        r.save_attitude(record.id, attitude)

    with Relationship(db) as r:
        loaded = r.get_record("subj_alice", owner_id="ani")

    assert loaded is not None
    assert loaded.subjective_state == state
    assert loaded.subjective_state.familiarity == 0.0
    assert loaded.subjective_state.affinity is None
    assert loaded.other_attitude_estimate == attitude


# -- append-only history (§9) --------------------------------------------


def test_history_appends_and_reloads_without_mutating_older_rows(db):
    first = RelationshipChange(
        changed_at=FIXED_NOW.isoformat(),
        changes={"trust": {"previous": None, "new": 0.4}},
        evidence_ids=("event_1",),
        source="model_proposal",
        reason="first meaningful exchange",
        confidence=0.6,
    )
    second = RelationshipChange(
        changed_at=FIXED_NOW.isoformat(),
        changes={"trust": {"previous": 0.4, "new": 0.7}},
        evidence_ids=("event_2", "event_3"),
        source="explicit_confirmation",
    )
    with Relationship(db) as r:
        _seed(r)
        record = r.create_record("ani", "subj_alice")
        r.record_change(record.id, first)
        r.record_change(record.id, second)

        history = r.get_history(record.id)
        assert history == [first, second]
        first_snapshot = history[0]

    with Relationship(db) as r:
        history = r.get_history(record.id)

    assert len(history) == 2
    assert history[0] == first_snapshot
    assert history[0].reason == "first meaningful exchange"
    assert history[1].evidence_ids == ("event_2", "event_3")
    assert history[1].reason is None


# -- schema and persistence ----------------------------------------------


def test_fresh_database_migrates_cleanly(tmp_path):
    path = tmp_path / "fresh.sqlite3"
    with Store(path):
        pass

    conn = sqlite3.connect(path)
    try:
        version = conn.execute("PRAGMA user_version").fetchone()[0]
        tables = {
            row[0]
            for row in conn.execute(
                "SELECT name FROM sqlite_master WHERE type = 'table'"
            )
        }
    finally:
        conn.close()

    assert version == SCHEMA_VERSION
    assert {
        "subjects",
        "subject_aliases",
        "relationship_records",
        "subjective_state",
        "relationship_assessments",
        "assessment_confirmations",
        "attitude_estimates",
        "relationship_changes",
    } <= tables


def test_reopening_same_path_reloads_persisted_data(db):
    with Relationship(db, clock=_clock) as r:
        _seed(r)
        record = r.create_record("ani", "subj_alice")

    with Relationship(db, clock=_clock) as r:
        loaded = r.get_record("subj_alice", owner_id="ani")
        assert loaded is not None
        assert loaded.id == record.id
        assert loaded.created_at == FIXED_NOW.isoformat()
        found = r.find_subject_by_alias("qq", "qq-alice")
        assert found is not None and found.id == "subj_alice"
        ani = r.get_subject("ani")
        assert ani is not None and ani.kind == "agent"

        dump = r.export()

    assert dump["schema_version"] == SCHEMA_VERSION
    assert [s["id"] for s in dump["subjects"]] == ["subj_alice"]
    assert dump["records"][0]["id"] == record.id
