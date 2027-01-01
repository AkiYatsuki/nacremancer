"""Migration of legacy relationship SQLite records into Person Profiles."""

from __future__ import annotations

from datetime import UTC, datetime

from nacremancer.legacy.relationship_store import Store
from nacremancer.relationship.models import (
    RelationshipAssessment,
    RelationshipRecord,
    Subject,
    SubjectiveState,
)
from scripts.migrate.migrate_relationship_to_person import migrate


def _seed_legacy(db):
    now = datetime(2026, 1, 2, 3, 4, 5, tzinfo=UTC)
    with Store(db) as store:
        store.upsert_subject(Subject("subj_ani", "agent"))
        store.upsert_subject(Subject("subj_user", "human"))
        record = RelationshipRecord(
            id="rec1",
            owner_id="subj_ani",
            target_subject_id="subj_user",
            created_at=now.isoformat(),
            subjective_state=SubjectiveState(),
            assessments=[],
            other_attitude_estimate=None,
            history=[],
        )
        store.insert_record(record)
        store.save_subjective_state(
            record.id,
            SubjectiveState(affinity=0.93, trust=0.94),
            now.isoformat(),
        )
        store.upsert_assessment(
            record.id,
            RelationshipAssessment(
                type_id="friend",
                status="active",
                basis="behavioral_inference",
                confidence=0.85,
                assessed_at="2026-01-02T03:04:05+00:00",
            ),
        )


def test_migration_dry_run_then_idempotent_apply(tmp_path):
    db = tmp_path / "relationship.sqlite3"
    persons = tmp_path / "persons"
    _seed_legacy(db)

    assert migrate(db, persons, apply=False) == 0
    assert not persons.exists()

    assert migrate(db, persons, apply=True) == 0
    profile_path = persons / "subj_user.md"
    assert profile_path.is_file()
    text = profile_path.read_text(encoding="utf-8")
    assert '"affinity": 0.93' in text
    assert '"trust": 0.94' in text
    assert 'friend (active)' not in text  # structured state, not rendered text
    assert '"type_id": "friend"' in text
    assert list(tmp_path.rglob("relationship.sqlite3.person-bak-*"))
    revision = text.split("revision: ", 1)[1].splitlines()[0]

    # Re-running applies nothing and does not bump the profile revision.
    assert migrate(db, persons, apply=True) == 0
    assert profile_path.read_text(encoding="utf-8").split("revision: ", 1)[1].splitlines()[0] == revision
