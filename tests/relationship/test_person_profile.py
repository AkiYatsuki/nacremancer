"""Person Profile storage and default Relationship integration."""

from __future__ import annotations

from datetime import UTC, datetime

import pytest

import nacremancer.persona as persona_module
from nacremancer.person_profile import PersonProfileStore
from nacremancer.persona import clear_cache
from nacremancer.relationship import Relationship
from nacremancer.relationship.models import Subject
from nacremancer.relationship.render import ensure_identity, ensure_record_after_interaction


def _mk_persona(tmp_path):
    directory = tmp_path / "personas" / "ani"
    directory.mkdir(parents=True)
    (directory / "persona.toml").write_text('name = "Ani"\n', encoding="utf-8")
    (directory / "core.md").write_text("# Ani\n", encoding="utf-8")
    return directory


def test_default_relationship_uses_person_profile_markdown(tmp_path, monkeypatch):
    directory = _mk_persona(tmp_path)
    monkeypatch.setenv("NACRE_PERSONA", str(directory))
    clear_cache()
    try:
        now = datetime(2026, 1, 2, 3, 4, 5, tzinfo=UTC)
        with Relationship(clock=lambda: now) as rel:
            ensure_identity(rel, owner_id="subj_ani", target_id="subj_user")
            record = ensure_record_after_interaction(
                rel, owner_id="subj_ani", target_id="subj_user"
            )
            rel.apply_proposal(
                "subj_user",
                {"dimension_updates": {"affinity": 0.75, "trust": 0.5}},
                owner_id="subj_ani",
            )

        profile_path = directory / "memory" / "persons" / "subj_user.md"
        assert profile_path.is_file()
        assert not (directory / "memory" / "relationship.sqlite3").exists()
        text = profile_path.read_text(encoding="utf-8")
        assert "person_id: subj_user" in text
        assert '"affinity": 0.75' in text

        # Reload from disk and verify values/history round-trip unchanged.
        with Relationship(clock=lambda: now) as reloaded:
            loaded = reloaded.get_record("subj_user", "subj_ani")
            assert loaded is not None
            assert loaded.id == record.id
            assert loaded.subjective_state.affinity == 0.75
            assert loaded.subjective_state.trust == 0.5
            assert loaded.history
            assert reloaded.get_subject("subj_ani").kind == "agent"
    finally:
        clear_cache()


def test_profile_sections_update_without_touching_relationship(tmp_path):
    store = PersonProfileStore(tmp_path / "persons")
    profile, created = store.create("subj_user", owner_id="subj_ani")
    assert created is True
    profile.relationship = {
        "record_id": "r1",
        "owner_id": "subj_ani",
        "target_subject_id": "subj_user",
        "created_at": "2026-01-01T00:00:00+00:00",
        "subjective_state": {
            "familiarity": 0.4,
            "affinity": 0.9,
            "trust": 0.8,
            "comfort": 0.7,
        },
        "assessments": [],
        "other_attitude_estimate": None,
    }
    store.save(profile)
    updated = store.update_section(
        "subj_user", "understanding", "Likes late-night conversations."
    )
    assert updated.sections["Understanding"] == "Likes late-night conversations."

    reloaded = PersonProfileStore(tmp_path / "persons").load("subj_user")
    assert reloaded is not None
    assert reloaded.sections["Understanding"] == "Likes late-night conversations."
    assert reloaded.relationship["subjective_state"]["affinity"] == 0.9
